"""
Single spikes, saccades, blinks and trials of the stimuli in the record master.

A RecordMaster has one row per frame of `main_tp`, but spikes, saccades and blinks happen between the
frames. Here each of them is stored on the row of the frame it falls in, with its exact time as the
value (in samples, on the same clock as `main_tp`). They are exported, imported and sliced with a
Data_Pipe like any other stream, without being binned at the frame rate.

In the synchronisation notebook, once reM["S_matrix"] is set:

    add_spikes(reM, phy_dict, good_clusters, title_dict)
    add_events(reM, "saccades", detect_saccades(ellipses, fps), cam_tp)
    add_events(reM, "blinks", detect_blinks(ellipses, fps), cam_tp)
    add_events(reM, "osr_trials", detect_trials(reM, "ommited_stimulus", marker))   #The other stimuli are in TRIALS
    export_record(path, reM)

From there on, the h5 file is all that is needed:

    reM = import_record(path)
    get_spikes(reM, 5)                             #All the spike times of cluster 5
    get_events(reM, "saccades")                    #Dataframe with one row per saccade
    get_events(reM, "osr_trials")                  #Dataframe with one row per flash train, without the ones to discard
    plot_recap_from_reM(reM, "cell_summary.pdf")   #In theonerig.plotting

These functions work on the first sequence of the RecordMaster.
"""

__all__ = ['add_spikes', 'add_events', 'get_spikes', 'get_events', 'get_phy_dict', 'get_stim_spike_counts',
           'get_spike_responses', 'get_osr_responses', 'event_raster', 'event_psth', 'detect_saccades', 'detect_blinks',
           'find_stim_start', 'detect_trials', 'TRIALS', 'add_waveforms', 'get_waveforms']

import numpy as np
import pandas as pd

from .core import DataChunk
from .processing import process_sta_batch, direction_selectivity
from .utils import group_direction_response


#Name of the stream with the trials of each stimulus, and with the time when they were really shown
TRIALS = {"ommited_stimulus":"osr_trials", "moving_gratings":"gratings_trials", "chirp_am":"am_trials", "chirp_freq_epoch":"fm_trials"}


def _set_stream(reM, name, datachunk, **attrs):
    """Set a stream of the first sequence, replacing the existing one, so that a notebook cell can be run again."""
    if name in reM[0].keys():
        del reM[0][name]
    datachunk.attrs.update(attrs)
    reM[name] = datachunk


def _frame_edges(reM):
    """Limits of all the frames: main_tp, and the end of the last frame."""
    tp = np.array(reM[0]["main_tp"])
    return np.append(tp, 2*tp[-1]-tp[-2])


def add_spikes(reM, phy_dict, good_clusters, title_dict=None, sampling_rate=30000):
    """
    Add the single spikes of the good clusters to a RecordMaster, in the streams "spike_times",
    "spike_clusters", "spike_templates" and "spike_amplitudes". A row is a frame, a column the n-th spike of
    that frame, and -1 means no spike. The spike templates are saved in the stream "templates", where rows are
    not frames.
    The spikes that other clusters have in the templates of the good ones are saved too, because
    `plot_spike_amplitudes_kilo` shows all the spikes of a template.

    params:
        - reM: RecordMaster to modify
        - phy_dict: Phy result dictionnary (see utils.phy_results_dict())
        - good_clusters: List of the cluster ids to save
        - title_dict: Dictionnary of the recap title: keys(condition, date, record_name, record_id, project, From_Lab_Book)
        - sampling_rate: Sampling rate of the spike times and of main_tp
    """
    phy   = {k:np.ravel(phy_dict[k]) for k in ["spike_times", "spike_clusters", "spike_templates", "amplitudes"]}
    good  = sorted(int(c) for c in good_clusters)
    edges = _frame_edges(reM)

    good_templates = np.unique(phy["spike_templates"][np.isin(phy["spike_clusters"], good)])
    keep  = np.isin(phy["spike_templates"], good_templates)
    keep &= (phy["spike_times"]>=edges[0]) & (phy["spike_times"]<edges[-1]) #As in S_matrix
    keep  = np.flatnonzero(keep)
    keep  = keep[np.argsort(phy["spike_times"][keep], kind="stable")]

    times = phy["spike_times"][keep].astype(np.int64)
    row   = np.searchsorted(edges, times, side="right") - 1
    col   = np.arange(len(row)) - np.searchsorted(row, row) #Rank of the spike in its frame
    assert len(times)>0 and times[-1]<2**31, "No spike to save, or a record too long for 32 bits integers"

    for name, values, dtype in [("spike_times", times, np.int32),
                                ("spike_clusters", phy["spike_clusters"][keep], np.int32),
                                ("spike_templates", phy["spike_templates"][keep], np.int32),
                                ("spike_amplitudes", phy["amplitudes"][keep], np.float32)]:
        stream = np.full((len(edges)-1, col.max()+1), -1, dtype=dtype)
        stream[row, col] = values
        attrs = {} if name!="spike_times" else {"good_clusters":good, "title_dict":title_dict, "sampling_rate":sampling_rate}
        _set_stream(reM, name, DataChunk(stream, idx=0, group="cell", fill=-1), **attrs)

    templates = phy_dict["templates"]
    _set_stream(reM, "templates", DataChunk(templates.reshape(-1, templates.shape[2]), idx=0, group="cell"),
                shape=list(templates.shape), channel_map=np.ravel(phy_dict["channel_map"]).tolist(),
                channel_positions=phy_dict["channel_positions"].tolist(), not_in_time=True)


def add_events(reM, name, events, cam_tp=None, **attrs):
    """
    Add saccades, blinks or other events to a RecordMaster, in a stream with the columns of the dataframe.
    Each event is on the row of the frame in which it starts. The other rows are 0.

    params:
        - reM: RecordMaster to modify
        - name: Name of the stream. The recap plots use "saccades" and "blinks".
        - events: Dataframe with one row per event and only numerical columns: either "sample" (start of the event on the
            clock of main_tp), or "camera_frame" and optionally "camera_frame_end", to use with cam_tp. Events with
            0 in a column "valid" are saved, but `get_events` leaves them out.
        - cam_tp: Timepoints of the camera frames, on the clock of main_tp. Check that there is one per frame of the video:
            if some are missing, all the events after them are shifted.
        - attrs: Notes to save with the stream, for instance the units of the columns
    """
    events = events.copy()
    if cam_tp is not None:
        if "camera_frame_end" in events:
            events.insert(0, "sample_end", np.asarray(cam_tp)[events["camera_frame_end"]])
        events.insert(0, "sample", np.asarray(cam_tp)[events["camera_frame"]])

    edges = _frame_edges(reM)
    row   = np.searchsorted(edges, events["sample"], side="right") - 1
    if len(np.unique(row))<len(row) or np.any((row<0) | (row>=len(edges)-1)):
        raise ValueError("Two events in the same frame, or an event outside of the record")

    stream = np.zeros((len(edges)-1, events.shape[1]))
    stream[row] = events.to_numpy(dtype=float)
    _set_stream(reM, name, DataChunk(stream, idx=0, group="data"), columns=list(events.columns),
                integers=[c for c in events if events[c].dtype.kind in "iub"], **attrs)


def get_spikes(reM, cluster=None):
    """
    Retrieve single spikes, in order of time and on the clock of main_tp.

    params:
        - reM: RecordMaster made with `add_spikes`
        - cluster: Id of the cluster. If None, all the good clusters are returned.

    return:
        - Array of the spike times of the cluster, or dictionnary of these arrays with the cluster ids as keys
    """
    times, clusters = np.array(reM["spike_times"][0]), np.array(reM["spike_clusters"][0])
    if cluster is not None:
        return times[clusters==cluster]
    return {c:times[clusters==c] for c in reM["spike_times"][0].attrs["good_clusters"]}


def get_events(reM, name, valid_only=True):
    """
    Retrieve the events saved with `add_events`.

    params:
        - reM: RecordMaster
        - name: Name of the stream
        - valid_only: Flag to leave out the events with 0 in the column "valid", if there is one

    return:
        - Dataframe with one row per event: the saved columns, "frame" (row of the RecordMaster) and "stimulus" (name
        of the stimulus on the screen when the event starts, or "no_stim")
    """
    stream = reM[name][0]
    frame  = np.flatnonzero(stream[:,0])
    events = pd.DataFrame(np.array(stream)[frame], columns=stream.attrs["columns"])
    events = events.astype({c:np.int64 for c in stream.attrs["integers"]})
    events.insert(0, "frame", frame)
    events["stimulus"] = "no_stim"
    for stim_name in reM[0].get_names_group("stim"):
        for slice_ in reM[0].get_slice(stim_name):
            events.loc[(frame>=slice_.start) & (frame<slice_.stop), "stimulus"] = stim_name
    if valid_only and "valid" in events:
        events = events[events["valid"]==1].reset_index(drop=True)
    return events


def get_phy_dict(reM):
    """
    Rebuild from a RecordMaster the phy dictionnary used by the plotting functions, with the clusters saved by `add_spikes`.

    params:
        - reM: RecordMaster made with `add_spikes`

    return:
        - Dictionnary of the arrays amplitudes, channel_map, channel_positions, spike_clusters, spike_templates,
        spike_times, templates and good_clusters
    """
    is_spike  = np.array(reM["spike_clusters"][0])>=0 #The first frame can start before time 0
    templates = reM["templates"][0]
    shape     = templates.attrs["shape"]
    phy_dict  = {k:np.array(reM[k][0])[is_spike] for k in ["spike_times", "spike_clusters", "spike_templates"]}
    phy_dict["amplitudes"]        = np.array(reM["spike_amplitudes"][0])[is_spike]
    phy_dict["templates"]         = np.array(templates)[:shape[0]*shape[1]].reshape(shape)
    phy_dict["channel_map"]       = np.array(templates.attrs["channel_map"]).reshape(-1,1)
    phy_dict["channel_positions"] = np.array(templates.attrs["channel_positions"])
    phy_dict["good_clusters"]     = np.array(reM["spike_times"][0].attrs["good_clusters"])
    return phy_dict


def get_stim_spike_counts(reM, stim_name):
    """
    Retrieve a stimulus and the number of spikes of the good clusters during each of its frames, counted on the
    single spikes. It is what a Data_Pipe gives with S_matrix. If the reM has the trials of the stimulus (see `detect_trials`), the
    spikes are counted when each trial was really shown. The repeats of the chirps with a wrong frame are left out, but not the
    gratings, where some frames more do not matter for the number of spikes and all the directions need the same number of trials.

    params:
        - reM: RecordMaster made with `add_spikes`
        - stim_name: Name of the stimulus

    return:
        - Dictionnary of stim_inten, of shape (t, ...), and spike_counts, of shape (t, n_cell)
    """
    slice_ = reM[0].get_slice(stim_name)[0]
    stim   = np.array(reM[stim_name][0][slice_])
    frames = np.arange(slice_.start, slice_.stop)
    if stim_name!="ommited_stimulus" and TRIALS.get(stim_name) in reM[0].keys():
        trials = get_events(reM, TRIALS[stim_name], valid_only=False)
        frames = (trials["frame"].to_numpy()[:,None] + np.arange(len(stim)//len(trials))).ravel()
        if stim_name!="moving_gratings":
            valid        = np.repeat(trials["valid"].to_numpy()==1, len(stim)//len(trials))
            stim, frames = stim[valid], frames[valid]
    edges  = _frame_edges(reM)
    counts = [np.searchsorted(times, edges[frames+1]) - np.searchsorted(times, edges[frames]) for times in get_spikes(reM).values()]
    return {"stim_inten":stim, "spike_counts":np.array(counts, dtype=float).T}


def get_spike_responses(reM, Hw=16, n_repeat=5):
    """
    Compute the responses of the good clusters to the stimuli of the recap plot from their single spikes.

    params:
        - reM: RecordMaster made with `add_spikes`
        - Hw: Length in frames of the STA
        - n_repeat: Number of repeats of the moving gratings

    return:
        - Dictionnary of the responses, to pass to `plotting.plot_recap_vivo_ephy_kilo` as keyword arguments
    """
    responses = {}
    for stim_name, key in [("checkerboard", "checkerboard"), ("fullfield_flicker", "fullfield_fl"), ("chirp_am", "chirp_am"),
                           ("chirp_freq_epoch", "chirp_fm"), ("moving_gratings", "moving_gratings")]:
        if stim_name not in reM[0].keys():
            continue
        data = get_stim_spike_counts(reM, stim_name)
        if key in ["checkerboard", "fullfield_fl"]:
            responses[key] = process_sta_batch(**data, Hw=Hw, Fw=0, return_pval=True)
        elif key=="moving_gratings":
            responses[key] = direction_selectivity(group_direction_response(data["stim_inten"], data["spike_counts"], n_repeat))
        else:
            responses[key] = (data["stim_inten"], data["spike_counts"])
    return responses


def get_osr_responses(reM, cluster, before=20, after=40):
    """
    Align the spikes of a cell to the end of the flash trains of the omitted stimulus. The trains to discard are left out.

    params:
        - reM: RecordMaster with the streams of `add_spikes` and the events "osr_trials" (see `detect_trials`)
        - cluster: Cluster id of the cell
        - before: Number of frames before the first flash
        - after: Number of frames after the last flash

    return:
        - Dictionnary with a key (n_flashes, polarity) for each type of train, where polarity is 1 for ON flashes and -1 for OFF
            flashes. The values are dictionnaries of:
                - raster: List with the spike times of each train, in seconds from the end of the last flash
                - counts: Number of spikes in each frame, of shape (n_train, n_frame)
                - time: Center of the frames, in seconds from the end of the last flash
    """
    trials    = get_events(reM, "osr_trials")
    edges     = _frame_edges(reM)
    times     = get_spikes(reM, cluster)
    counts    = np.diff(np.searchsorted(times, edges))
    rate      = reM["spike_times"][0].attrs["sampling_rate"]
    responses = {}
    for key, group in trials.groupby(["n_flashes", "polarity"]):
        rows  = [(first-before, np.searchsorted(edges, end)+after, end) for first, end in zip(group["frame"], group["sample_end"])]
        start = rows[0][0] - rows[0][1] + after
        responses[key] = {"raster":[(times[(times>=edges[a]) & (times<edges[z])]-end)/rate for a, z, end in rows],
                          "counts":np.array([counts[a:z] for a, z, _ in rows]),
                          "time":(np.arange(start, after)+.5)*np.median(np.diff(edges))/rate}
    return responses


def event_raster(spike_times, event_times, before=.5, after=.5, sampling_rate=30000):
    """
    Align the spikes of a cell to events.

    params:
        - spike_times: Sorted spike times of the cell (see `get_spikes`)
        - event_times: Times of the events, on the same clock
        - before, after: Limits of the window around the events, in seconds. Spikes exactly at the limits are left out.
        - sampling_rate: Sampling rate of the times

    return:
        - List with, for each event, the array of the spike times relative to it, in seconds. It can be passed to plt.eventplot.
    """
    raster = []
    for event in np.asarray(event_times, dtype=np.int64):
        start = np.searchsorted(spike_times, event-round(before*sampling_rate), side="right")
        stop  = np.searchsorted(spike_times, event+round(after*sampling_rate), side="left")
        raster.append((spike_times[start:stop]-event)/sampling_rate)
    return raster


def event_psth(raster, before=.5, after=.5, bin_s=.02):
    """
    Compute the mean response to the events of a raster.

    params:
        - raster: List of arrays obtained with `event_raster`
        - before, after: Limits of the window used for the raster, in seconds
        - bin_s: Duration of the bins, in seconds

    return:
        - Centers of the bins in seconds, mean and standard error across the events in spikes per second
    """
    edges = np.linspace(-before, after, round((before+after)/bin_s)+1)
    rate  = np.zeros((len(raster), len(edges)-1))
    for i, spikes in enumerate(raster):
        rate[i] = np.histogram(spikes, edges)[0]/bin_s
    return (edges[:-1]+edges[1:])/2, rate.mean(axis=0), rate.std(axis=0, ddof=1)/np.sqrt(len(rate))


def detect_saccades(ellipses, fps, min_amplitude=4, min_speed=6, min_snr=5, max_jumps=3, blink_margin=.3, return_all=False):
    """
    Detect the saccades in the position of the pupil. A saccade is a sudden shift after which the eye stays in the new
    position. The median position in the 250ms before each camera frame is compared with the one in the 250ms after it,
    leaving 50ms for the movement, and the local maxima of this shift are saccades if they are:
        - large: more than min_amplitude
        - fast: more than min_speed in 33ms, which excludes the drifts
        - above noise: more than min_snr times the noise of the trace, measured around a line fitted to each window, so
          that the slow slide that often follows a saccade does not count as noise
        - isolated: at most max_jumps fast movements in the second around, to exclude traces bouncing between two positions
        - far from blinks: no frame without pupil within blink_margin
    At 30 frames per second a small saccade is often split between two frames and can be missed, and a movement of the lids
    or of the face can pass for a saccade: check the detected events on the video of the eye.

    params:
        - ellipses: Ellipses of the pupil, of shape (n_frame, 5): the center comes first, and a frame without pupil is 0
        - fps: Frame rate of the camera
        - min_amplitude: Minimum amplitude, in pixels of the camera
        - min_speed: Minimum speed, in pixels per 33ms
        - min_snr: Minimum ratio of amplitude and noise
        - max_jumps: Maximum number of fast movements in the second around the event
        - blink_margin: Minimum distance from a frame without pupil, in seconds
        - return_all: Flag to return all the shifts, with the measures used for the selection, instead of the saccades only

    return:
        - Dataframe with one row per saccade: camera_frame (first frame in movement), dx, dy (positive downwards in the
        image), amplitude, speed and snr
    """
    position = np.array(ellipses, dtype=float)[:,:2]
    lost     = np.asarray(ellipses, dtype=float)[:,2]==0
    position[lost] = np.nan
    n, window, move, lag = len(position), max(3, round(.25*fps)), max(1, round(.05*fps)), max(1, round(fps/30))

    #Shift of the median position around each frame, and its local maxima: one event every 100ms at most
    median   = np.nanmedian(np.lib.stride_tricks.sliding_window_view(position, window, axis=0), axis=-1)
    frames   = np.arange(window, n-window-move)
    before   = median[frames-window]
    shift    = median[frames+move]-before
    distance = np.nan_to_num(np.hypot(*shift.T))
    reach    = max(1, round(.1*fps))
    around   = np.lib.stride_tricks.sliding_window_view(np.pad(distance, reach), 2*reach+1)
    is_max   = (distance==around.max(axis=1)) & (distance>2) & (around.argmax(axis=1)==reach)
    frames, before, shift, amplitude = frames[is_max], before[is_max], shift[is_max], distance[is_max]

    #Speed along the direction of the shift. The onset is the first frame of the fastest part of the movement.
    offsets   = np.arange(-1-move-window//2, 2*move+window//2+1)
    direction = shift/amplitude[:,None]
    along     = np.sum((position[np.clip(frames[:,None]+offsets, 0, n-1)]-before[:,None])*direction[:,None], axis=2)
    speeds    = np.nan_to_num(along[:,lag:]-along[:,:-lag], nan=-1e3)
    row, best = np.arange(len(frames)), speeds.argmax(axis=1)
    speed     = speeds[row, best]
    single    = np.stack([along[row, best+i+1]-along[row, best+i] for i in range(lag)], axis=1)
    onset     = frames + offsets[best] + 1 + np.argmax(single>.25*speed[:,None], axis=1)

    #Noise around a line, before and after the movement
    def noise(start):
        trace = position[np.clip(start[:,None]+np.arange(window), 0, n-1)]
        x     = (np.arange(window)-(window-1)/2)[None,:,None]
        trace = trace-np.nanmean(trace, axis=1, keepdims=True)
        trace = trace-x*np.nansum(x*trace, axis=1, keepdims=True)/np.sum(x**2)
        return np.sqrt(np.nanmean(np.sum(trace**2, axis=2), axis=1)*window/(window-2))
    snr = amplitude/np.maximum(np.maximum(noise(onset-window), noise(onset+move)), .3)

    #Frames without pupil and fast movements in the surroundings
    def count_between(flags, start, stop):
        total = np.append(0, np.cumsum(flags))
        return total[np.clip(stop, 0, n)]-total[np.clip(start, 0, n)]
    margin    = round(blink_margin*fps)
    lost_near = count_between(lost, onset-margin, onset+move+margin)
    is_fast   = np.append(np.zeros(lag, dtype=bool), np.hypot(*(position[lag:]-position[:-lag]).T)>min_speed)
    jumps     = count_between(is_fast & ~np.append(False, is_fast[:-1]), onset-round(.5*fps), onset+round(.5*fps))

    events = pd.DataFrame({"camera_frame":onset, "dx":shift[:,0], "dy":shift[:,1], "amplitude":amplitude, "speed":speed,
                           "snr":snr, "jumps":jumps, "lost_near":lost_near})
    if return_all:
        return events
    events = events[(amplitude>min_amplitude) & (speed>min_speed) & (snr>min_snr) & (jumps<=max_jumps) & (lost_near==0)]

    #The same movement can give two maxima: only the largest is kept
    keep = []
    for i, event in events.sort_values("camera_frame").iterrows():
        if keep and event["camera_frame"]-events.loc[keep[-1], "camera_frame"]<.1*fps:
            if event["amplitude"]>events.loc[keep[-1], "amplitude"]:
                keep[-1] = i
        else:
            keep.append(i)
    return events.loc[keep, ["camera_frame", "dx", "dy", "amplitude", "speed", "snr"]].reset_index(drop=True)


def detect_blinks(ellipses, fps, max_gap=1/3, min_open=1):
    """
    Detect the blinks as the episodes in which the pupil is not found, and mark the isolated ones.
    A mouse often closes the eye several times in a row: closures separated by less than max_gap are the same blink. A
    blink is valid if the eye stays open for min_open before its first closure and after its last one.
    On closed lids the tracking sometimes returns a flat ellipse instead of 0. These frames are not counted in the blink,
    but a blink with one of them in its surroundings is not valid.
    Grooming is not recognised: check the video, and set valid to 0 for the blinks in which a paw covers the eye.

    params:
        - ellipses: Ellipses of the pupil, of shape (n_frame, 5): the axes are the columns 2 and 3, and a frame without
            pupil is 0
        - fps: Frame rate of the camera
        - max_gap: Frames without pupil closer than this, in seconds, belong to the same blink
        - min_open: Time with the eye open that a valid blink needs on each side, in seconds

    return:
        - Dataframe with one row per blink: camera_frame and camera_frame_end (first and last frame without pupil),
        lost_frames (number of frames without pupil), closures (number of times the pupil is lost) and valid (1 or 0)
    """
    ellipses = np.asarray(ellipses, dtype=float)
    lost     = np.flatnonzero(ellipses[:,2]==0)
    start    = np.flatnonzero(np.diff(lost, prepend=-np.inf)>max_gap*fps)
    stop     = np.append(start[1:], len(lost))[:len(start)] #Empty if there is no blink
    first, last = lost[start], lost[stop-1]
    closures = [1+np.sum(np.diff(lost[i:j])>1) for i,j in zip(start, stop)]

    #The lids are still moving in the frames next to the blink: there, a flat ellipse is expected
    margin, moving = round(min_open*fps), max(1, round(fps/15))
    def is_open(frames):
        if len(frames)>0 and (frames[0]<0 or frames[-1]>=len(ellipses)):
            return False
        axes = np.sort(ellipses[frames,2:4], axis=1)
        return np.all(axes[:,0]>.6*axes[:,1]) #Never true in a frame without pupil, where both are 0
    valid = [is_open(np.append(np.arange(i-margin, i-moving), np.arange(j+moving+1, j+margin+1))) for i,j in zip(first, last)]

    return pd.DataFrame({"camera_frame":first, "camera_frame_end":last, "lost_frames":stop-start,
                         "closures":np.array(closures, dtype=int), "valid":np.array(valid, dtype=int)})


def find_stim_start(reM, stim_name, marker, search=12000):
    """
    Find the frame where a stimulus starts, from the barcode shown before it.

    During the synchronisation a stimulus is searched around the time written in the QDSpy log. If the clocks of the two computers
    differ too much, the real start is out of reach and the most similar part of the marker is taken instead. It can look perfect:
    the marker of the moving gratings is the same every 5 gratings. Only the barcode tells the real start.

    params:
        - reM: RecordMaster with the stimulus and the stream "signals"
        - stim_name: Name of the stimulus
        - marker: Planned marker of the whole stimulus, barcode included: `unpack_stim_npy(stim_folder, md5)[1]`
        - search: Number of frames to search before and after the stream, when the barcode is not where it should be

    return:
        - Frame of the first image after the barcode. This is the start of the stream if the synchronisation was right.
    """
    stim    = reM[0]._data_dict[stim_name][0]
    barcode = np.array(marker)[:int(stim.attrs["first_frame_id"])]
    shown   = np.array(reM["signals"][0])

    def match(start):
        return np.mean(shown[start-len(barcode):start]==barcode) if len(barcode)<=start<=len(shown) else 0

    if match(stim.idx)>.8: #Some levels can be misread
        return stim.idx
    starts = np.arange(max(stim.idx-search, 0), min(stim.idx+search, len(shown)))
    found  = starts[[match(start)>.95 for start in starts]]
    if len(found)!=1:
        raise ValueError("The barcode of "+stim_name+" was not found around the frame "+str(stim.idx))
    return int(found[0])


def _first_shown(shown, planned, max_delay=30, misread=3):
    """
    Find when each planned image came on the screen, by comparing the marker that was recorded with the planned one.

    Among all the ways to go through the planned images, take the cheapest one. A frame where the image before stays on the screen
    costs 1, an image that is never shown costs 1, and a frame where the marker has not the level of the image costs `misread`. This
    must be more than 2: when the computer is too slow each image stays for two frames and the next one is dropped, so that
    one frame in two is different from the plan.

    params:
        - shown: Marker recorded, from the first image of the stimulus
        - planned: Planned marker, one level per image
        - max_delay: Highest number of frames between the planned position of an image and the real one
        - misread: Cost of a frame with a wrong level

    return:
        - Position in `shown` of each planned image, or of the next one if it was dropped, and number of frames with a wrong level
    """
    n = len(planned)
    if np.array_equal(shown[:n], planned):
        return np.arange(n), 0

    #state: number of frames of delay of the image on the screen, plus max_delay
    n_frame, n_state = n+max_delay, 2*max_delay+1
    states = np.arange(n_state)
    shown  = np.append(shown[:n_frame], np.full(max(0, n_frame-len(shown)), -1))
    levels = np.concatenate([np.full(max_delay, -2), planned, np.full(n_state, -3)]) #Before and after the stimulus
    wrong  = np.array([(levels[t+2*max_delay-states]!=shown[t]) & (levels[t+2*max_delay-states]!=-3) for t in range(n_frame)])
    cost   = np.full((n_frame, n_state), np.inf)
    cost[0, max_delay] = misread*wrong[0, max_delay]
    for t in range(1, n_frame):
        before      = cost[t-1]
        cost[t]     = before #The next image
        cost[t,1:]  = np.minimum(cost[t,1:], before[:-1]+1) #The same image again
        dropped     = np.minimum.accumulate((before+states)[::-1])[::-1] - states
        cost[t,:-1] = np.minimum(cost[t,:-1], dropped[1:]+1) #One image or more are dropped
        cost[t]    += misread*wrong[t]

    state = np.empty(n_frame, dtype=int)
    state[-1] = np.argmin(cost[-1])
    for t in range(n_frame-1, 0, -1):
        step = np.where(states>=state[t], states-state[t], 1)
        step[:max(0, state[t]-1)] = n_frame #A delay grows by one frame at a time
        state[t-1] = np.lexsort((step, cost[t-1]+step))[0]
    images = np.arange(n_frame) - (state-max_delay)
    return np.searchsorted(images, np.arange(n)), int(np.sum(wrong[np.arange(n_frame), state]))


def detect_trials(reM, stim_name, marker):
    """
    Find when each trial of a stimulus was really shown, and which trials to discard.

    The chirps, the moving gratings and the omitted stimulus are stored as planned, but the screen sometimes repeats a frame or
    drops one, and what follows comes at another time. The marker read by the photodiode, in the stream "signals", tells when. Only
    the times of the trials are corrected: the spikes, the saccades and the other stimuli are on the same clock and must not be moved.

    params:
        - reM: RecordMaster with the stimulus and the stream "signals"
        - stim_name: "ommited_stimulus", "moving_gratings", "chirp_am" or "chirp_freq_epoch"
        - marker: Planned marker of the whole stimulus, barcode included: `unpack_stim_npy(stim_folder, md5)[1]`

    return:
        - Dataframe with one row per trial, for `add_events(reM, TRIALS[stim_name], trials)`. A trial is a flash train of the omitted
        stimulus, a moving grating without the gray screen after it, or a repeat of a chirp:
            - sample: First frame of the trial, on the clock of main_tp
            - sample_end: First frame after the trial. It is the time zero of the omitted stimulus response.
            - n_flashes, polarity: Of a flash train. The polarity is 1 for ON flashes in a dark background, -1 for OFF flashes in a bright one.
            - period, frequency, direction: Of a grating, as in the stream: pixels, Hz and degrees
            - repeat: Rank of the trial among the identical ones, from 1
            - shift: Number of frames between the position of the trial in the stream of the stimulus and the real one
            - repeated, dropped: Number of frames repeated, and of images dropped, during the trial
            - valid: 0 for the trials to discard, 1 for the others. A flash train must be exactly as planned. In the other stimuli one
            frame repeated and one image dropped are accepted: the first image of a grating, for instance, is often one frame late.
    """
    stim    = reM[0]._data_dict[stim_name][0] #The whole sequence, even if it was placed too close to the end of the record
    start   = find_stim_start(reM, stim_name, marker)
    planned = np.array(marker)[int(stim.attrs["first_frame_id"]):]
    frame, n_wrong = _first_shown(np.array(reM["signals"][0])[start:], planned)
    if n_wrong>.05*len(planned):
        raise ValueError("The marker does not follow "+stim_name+" from the frame "+str(start))

    screen = np.array(stim, dtype=float).reshape(len(stim), -1)
    if stim_name=="ommited_stimulus": #Flashes of 3 frames and gaps of 2 between them. The background lasts at least 60 frames.
        first = np.append(0, np.flatnonzero(np.diff(screen[:,0]))+1)
        train = np.diff(np.append(first, len(screen)))<10
        begin = first[train & ~np.append(False, train[:-1])]
        end   = first[~train & np.append(False, train[:-1])]
        kind  = {"n_flashes":(end-begin+2)//5, "polarity":np.sign(screen[begin,0]-screen[begin-1,0])}
    elif stim_name=="moving_gratings":
        moving = screen.any(axis=1)
        begin  = np.flatnonzero(moving & ~np.append(False, moving[:-1]))
        end    = np.flatnonzero(np.append(False, moving) & ~np.append(moving, False))
        kind   = {"period":screen[begin,0], "frequency":screen[begin,2], "direction":screen[begin,1]}
    else:
        begin = np.arange(int(stim.attrs["n_repeat"])) * (len(stim)//int(stim.attrs["n_repeat"]))
        end   = begin + len(stim)//int(stim.attrs["n_repeat"])
        kind  = {}

    edges   = _frame_edges(reM)
    trials  = pd.DataFrame({"sample":edges[start+frame[begin]], "sample_end":edges[start+frame[end]], **kind})
    trials["repeat"]   = trials.groupby(list(kind)).cumcount()+1 if kind else np.arange(len(begin))+1
    trials["shift"]    = start+frame[begin] - (stim.idx+begin)
    change = np.diff(frame, prepend=-1) - 1 #Frames repeated just before an image, or -1 if the image before it was dropped
    trials["repeated"] = [ np.sum(np.maximum(change[a+1:z+1], 0)) for a, z in zip(begin, end)]
    trials["dropped"]  = [-np.sum(np.minimum(change[a+1:z+1], 0)) for a, z in zip(begin, end)]
    trials["valid"]    = (trials[["repeated","dropped"]].max(axis=1) <= (0 if stim_name=="ommited_stimulus" else 1)).astype(int)
    return trials.astype({c:np.int64 for c in trials if c!="frequency"})


def add_waveforms(reM, clusters, waveforms, labels, time_ms, **attrs):
    """
    Add to a RecordMaster the raw waveform of its cells, in the stream "raw_waveforms": mean, standard deviation and number of
    spikes. With two records sorted together, the waveforms before and after the treatment tell if a cell was followed well.

    params:
        - reM: RecordMaster to modify
        - clusters: List of the cluster ids
        - waveforms: List with, for each cluster, the list of its waveforms in each record: arrays of shape (n_spike, n_time)
        - labels: Names of the records
        - time_ms: Time of the samples in milliseconds
        - attrs: Notes to save with the stream, for instance the unit
    """
    stream = np.array([[[w.mean(axis=0), w.std(axis=0)] for w in cell] for cell in waveforms], dtype=np.float32)
    _set_stream(reM, "raw_waveforms", DataChunk(stream.reshape(len(stream), -1), idx=0, group="cell"), shape=list(stream.shape),
                clusters=[int(c) for c in clusters], labels=list(labels), time_ms=[float(t) for t in time_ms],
                n_spikes=[[len(w) for w in cell] for cell in waveforms], not_in_time=True, **attrs)


def get_waveforms(reM, cluster):
    """
    Retrieve the raw waveform of a cell saved with `add_waveforms`.

    return:
        - Time in milliseconds
        - Dictionnary with the names of the records as keys, and (mean, standard deviation, number of spikes) as values
    """
    stream = reM["raw_waveforms"][0]
    attrs  = stream.attrs
    idx    = attrs["clusters"].index(int(cluster))
    waves  = np.array(stream[idx]).reshape(attrs["shape"][1:])
    return np.array(attrs["time_ms"]), {label:(*wave, n) for label, wave, n in zip(attrs["labels"], waves, attrs["n_spikes"][idx])}

"""
Tests of theonerig.events on synthetic data, where the right answer is known. Run with pytest or `python tests/test_events.py`.
"""
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from theonerig.core import DataChunk, Data_Pipe, RecordMaster, export_record, import_record
from theonerig.events import *
from theonerig.plotting import plot_eye_events
from theonerig.utils import spike_to_dataChunk

GOOD = [2, 5]


def make_record(n_frame=6000, n_spike=40000):
    """A record with two good clusters and a third one, not good, that shares the template of cluster 5."""
    rng   = np.random.default_rng(0)
    reM   = RecordMaster([(DataChunk(np.arange(n_frame)*500-42, idx=0, group="sync"),
                           DataChunk(np.zeros(n_frame, dtype=int), idx=0, group="sync"))])
    times = rng.integers(0, (n_frame-1)*500, n_spike)
    times[:200] = np.arange(200)*500-42 #On the very limit between two frames
    times[200:220] = [-1000, n_frame*500]*10 #Outside of the record
    clusters = rng.choice([2, 5, 9], n_spike)
    order    = rng.permutation(n_spike) #The spikes need not be sorted
    phy_dict = {"spike_times":times[order,None], "spike_clusters":clusters[order],
                "spike_templates":np.where(clusters==9, 5, clusters)[order,None],
                "amplitudes":rng.random((n_spike,1)).astype(np.float32), "templates":rng.random((10,82,32), dtype=np.float32),
                "channel_map":np.arange(32)[:,None], "channel_positions":rng.random((32,2))}
    reM["S_matrix"]     = spike_to_dataChunk({c:times[clusters==c] for c in GOOD}, reM[0]["main_tp"])
    reM["checkerboard"] = DataChunk(rng.choice([-1.,1.], (1200,4,6)), idx=1000, group="stim")
    reM["chirp_am"]     = DataChunk(rng.random(600), idx=3000, group="stim")
    return reM, phy_dict


def save_and_load(reM):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "reM.h5")
        export_record(path, reM)
        return import_record(path)


def test_single_spikes():
    reM, phy_dict = make_record()
    add_spikes(reM, phy_dict, GOOD, {"record_id":"test"})
    add_spikes(reM, phy_dict, GOOD, {"record_id":"test"}) #Running the cell twice changes nothing
    reM = save_and_load(reM)

    times, clusters = phy_dict["spike_times"].ravel(), phy_dict["spike_clusters"]
    inside = (times>=-42) & (times<6000*500-42)
    assert inside.sum()==len(times)-20
    for c in GOOD:
        assert np.array_equal(get_spikes(reM, c), np.sort(times[inside & (clusters==c)]))
    assert list(get_spikes(reM))==GOOD
    assert reM["spike_times"][0].attrs["title_dict"]=={"record_id":"test"}
    assert reM[0]._data_dict["spike_times"][0].fill==-1 and reM["spike_times"][0].dtype==np.int32

    rebuilt = get_phy_dict(reM)
    assert len(rebuilt["spike_times"])==inside.sum() #Cluster 9 is there for its template
    for k in ["templates", "channel_map", "channel_positions"]:
        assert np.array_equal(rebuilt[k], phy_dict[k])
    order = np.lexsort((phy_dict["amplitudes"].ravel()[inside], times[inside]))
    again = np.lexsort((rebuilt["amplitudes"], rebuilt["spike_times"]))
    for k in ["spike_times", "spike_clusters", "spike_templates", "amplitudes"]:
        assert np.array_equal(phy_dict[k].ravel()[inside][order], rebuilt[k][again])


def test_counts_equal_S_matrix():
    reM, phy_dict = make_record()
    add_spikes(reM, phy_dict, GOOD)
    for stim_name in ["checkerboard", "chirp_am"]:
        pipe  = Data_Pipe(reM, [stim_name, "S_matrix", "spike_times", "spike_clusters"])
        pipe += stim_name
        data  = get_stim_spike_counts(reM, stim_name)
        assert np.array_equal(data["stim_inten"], pipe[0][stim_name])
        assert np.array_equal(data["spike_counts"], pipe[0]["S_matrix"])
        for i, c in enumerate(GOOD): #A Data_Pipe slices the single spikes too
            assert np.sum(pipe[0]["spike_clusters"]==c)==data["spike_counts"][:,i].sum()


def test_sta_is_the_mean_stimulus_before_the_spikes():
    reM, phy_dict = make_record()
    add_spikes(reM, phy_dict, GOOD)
    sta  = get_spike_responses(reM)["checkerboard"][0]
    stim = np.array(reM["checkerboard"][0][1000:2200])
    for i, c in enumerate(GOOD):
        frame = np.searchsorted(np.array(reM[0]["main_tp"]), get_spikes(reM, c), side="right")-1-1000
        frame = frame[(frame>=16) & (frame<1200)] #process_sta_batch leaves out the first Hw frames
        mean  = np.array([stim[frame-lag].mean(axis=0) for lag in range(15,-1,-1)])-stim.mean(axis=0)
        assert np.allclose(sta[i], mean/np.abs(mean).max(), atol=1e-9)


def test_events():
    reM, _ = make_record()
    cam_tp = 1000+np.arange(2500)*1000
    events = pd.DataFrame({"camera_frame":[10,700,900], "camera_frame_end":[12,701,950], "dx":[1.,-2.5,3.], "valid":[1,0,1]})
    add_events(reM, "blinks", events, cam_tp, units="pixels")
    add_events(reM, "blinks", events, cam_tp, units="pixels")
    reM   = save_and_load(reM)
    saved = get_events(reM, "blinks", valid_only=False)
    assert np.array_equal(saved[events.columns], events) and saved["sample"].tolist()==cam_tp[events["camera_frame"]].tolist()
    assert saved["sample_end"].tolist()==cam_tp[events["camera_frame_end"]].tolist()
    tp = np.array(reM[0]["main_tp"])
    assert np.all((tp[saved["frame"]]<=saved["sample"]) & (saved["sample"]<tp[saved["frame"]+1]))
    assert saved["stimulus"].tolist()==["no_stim", "checkerboard", "checkerboard"]
    assert get_events(reM, "blinks")["camera_frame"].tolist()==[10,900] and reM["blinks"][0].attrs["units"]=="pixels"
    try:
        add_events(reM, "saccades", pd.DataFrame({"sample":[5000,5001]}))
    except ValueError:
        pass
    else:
        raise AssertionError("Two events in one frame must not overwrite each other")


def test_raster_and_psth():
    raster = event_raster(np.array([0,15000,15001,30000,44999,45000]), [30000])
    assert np.allclose(raster[0], [-14999/30000, 0, 14999/30000]) #The spikes on the limits are left out
    time, mean, sem = event_psth([np.array([.005,.006]), np.array([])], bin_s=.02)
    assert len(time)==50 and np.isclose(mean[25], 50) and mean.sum()==mean[25] and np.isclose(sem[25], 50)


def test_detect_eye_events():
    for fps in [30, 60]:
        rng      = np.random.default_rng(1)
        n        = 120*fps
        position = np.full((n,2), 200.)
        position[:,0] += 8*np.sin(np.arange(n)/fps/6) #A slow drift is not a saccade
        saccades = [20*fps, 40*fps, 61*fps, 80*fps]
        for frame, (dx,dy) in zip(saccades, [(12,0), (-10,5), (0,-9), (15,15)]):
            position[frame:] += [dx,dy]
        position[100*fps:100*fps+3] += 20 #A flick of the trace that comes back is not a saccade
        ellipses = np.column_stack([position+rng.normal(0,.3,(n,2)), np.full((n,3), 30.)])
        for start, stop in [(50*fps,50*fps+4), (50*fps+8,50*fps+9), (110*fps,110*fps+20)]:
            ellipses[start:stop] = 0

        found = detect_saccades(ellipses, fps)
        assert found["camera_frame"].tolist()==saccades
        assert np.allclose(found[["dx","dy"]], [(12,0), (-10,5), (0,-9), (15,15)], atol=1.6)
        blinks = detect_blinks(ellipses, fps)
        assert blinks.columns.tolist()==["camera_frame", "camera_frame_end", "lost_frames", "closures", "valid"]
        assert blinks.to_numpy().tolist()==[[50*fps,50*fps+8,5,2,1], [110*fps,110*fps+19,20,1,1]]
        assert len(detect_blinks(ellipses[:40*fps], fps))==0


def test_isolated_blinks():
    for fps in [30, 60]:
        still = np.full((60*fps,5), 100.)
        for start in [fps//2, 10*fps, 20*fps, 20*fps+fps//2, 30*fps, 40*fps, 50*fps]:
            still[start:start+3] = 0
        moving = round(fps/15)
        still[30*fps-moving:30*fps,3]   = 20 #The lids are closing: still a good blink
        still[40*fps-moving-1,3]        = 20 #Flat ellipse, the eye was closed shortly before
        still[50*fps+3+fps//2,2]        = 20 #Flat along the other axis, the eye closes again shortly after
        still[9*fps:10*fps,2:4]         = 50 #A pupil that gets larger is not a closed eye
        blinks = detect_blinks(still, fps)
        assert blinks["valid"].tolist()==[0,1,0,0,1,0,0] #Too close to the start of the video, good, two close blinks...
        assert detect_blinks(still, fps, min_open=.25)["valid"].tolist()==[1,1,1,1,1,0,1]
        assert detect_blinks(still, fps, min_open=0)["valid"].tolist()==[1]*7


def test_plot_without_events():
    reM, phy_dict = make_record()
    add_spikes(reM, phy_dict, GOOD)
    still  = np.full((3000,5), 100.)
    cam_tp = 1000+np.arange(3000)*900
    add_events(reM, "saccades", detect_saccades(still, 30), cam_tp)
    assert len(get_events(reM, "saccades"))==0
    for lost in [[], [1500]]: #No blink, then a single one
        still[lost] = 0
        add_events(reM, "blinks", detect_blinks(still, 30), cam_tp)
        assert len(get_events(reM, "blinks"))==len(lost)
        axes = plot_eye_events(reM, 5)
        plt.gcf().canvas.draw()
        plt.close("all")
        assert [ax.get_title() for ax in axes[::2]]==["Saccades, n=0"]+[t+", n="+str(len(lost)) for t in ["Blink start", "Blink end"]]


if __name__=="__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)

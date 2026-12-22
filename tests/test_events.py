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
from theonerig.plotting import plot_eye_events, plot_osr, plot_waveforms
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


BARCODE = [3,3,0,0,0,2,2,4,4,4,1,1,3,3,3,0,0,2,1,1]


def show(reM, name, screen, marker, altered, start=1500, stored=1500, **attrs):
    """Record with a stimulus and the marker read by the photodiode while it was shown from the frame `start`. The marker has one level per
    image, and `altered` the number of frames that some images stay more, or -1 if they are dropped. `stored` is the place where the
    synchronisation put the stimulus. Return the record, the marker with its barcode, and the frame in which each image came."""
    marker = np.append(marker, [(marker[-1]+1)%5]*12) #There are some images after the stimulus
    stay   = np.ones(len(marker), dtype=int)
    for image, change in altered.items():
        stay[image] += change
    images  = np.repeat(np.arange(len(marker)), stay)
    signals = np.zeros(6000, dtype=int)
    signals[start-len(BARCODE):start] = BARCODE
    signals[start:start+len(images)]  = marker[images]
    reM_stim = RecordMaster([(reM[0]["main_tp"], DataChunk(signals, idx=0, group="sync"))])
    stim     = DataChunk(screen, idx=stored, group="stim")
    stim.attrs.update(first_frame_id=len(BARCODE), **attrs)
    reM_stim[name] = stim
    return reM_stim, np.append(BARCODE, marker), start+np.searchsorted(images, np.arange(len(marker)))


def show_osr(reM, altered, **kwargs):
    """Omitted stimulus with trains of 1, 3, 2, 1, 3, 2 ON flashes and then the same with OFF flashes. `altered` gives the number of frames
    added to some scenes. Return also the kind and the first image of each scene."""
    kinds, planned = [], []
    for _ in range(2):
        kinds += ["background"]
        planned += [120]
        for n in [1,3,2]*2:
            kinds += ["flash", "gap"]*n + ["background"]
            planned += [3, 2]*n + [60]
    kinds, planned = np.array(kinds), np.array(planned)
    is_off  = np.arange(len(kinds))>=len(kinds)//2
    screen  = np.repeat(np.where((kinds=="flash")!=is_off, 255., 0.), planned)
    first   = np.append(0, np.cumsum(planned)[:-1])
    altered = {first[scene]+planned[scene]-1:change for scene, change in altered.items()}
    return show(reM, "ommited_stimulus", screen, np.repeat(np.arange(4, 4+len(planned))%5, planned), altered, **kwargs) + (kinds, first)


def test_osr_trials():
    reM, phy_dict = make_record()
    main_tp   = np.array(reM[0]["main_tp"])
    n_flashes = [1,3,2]*4

    reM_osr, marker, frame, kinds, scene = show_osr(reM, {})
    first  = [i for i in range(len(kinds)) if kinds[i]=="flash" and kinds[i-1]=="background"]
    last   = [i+2*n-1 for i, n in zip(first, n_flashes)] #The gap after the last flash
    trials = detect_trials(save_and_load(reM_osr), "ommited_stimulus", marker)
    assert trials["sample"].tolist()==main_tp[1500+scene[first]].tolist()
    assert trials["sample_end"].tolist()==main_tp[1500+scene[last]].tolist()
    assert trials["n_flashes"].tolist()==n_flashes and trials["polarity"].tolist()==[1]*6+[-1]*6
    assert trials["repeat"].tolist()==[1,1,1,2,2,2]*2
    assert trials["valid"].all() and not trials[["shift","repeated","dropped"]].to_numpy().any()

    #A longer interval, a shorter gap between flashes, a longer flash, and a longer gap after the last flash
    altered = {first[1]-1:2, first[4]+1:-1, first[7]+2:3, last[9]:1}
    reM_osr, marker, frame, kinds, scene = show_osr(reM, altered)
    trials = detect_trials(reM_osr, "ommited_stimulus", marker)
    assert trials["sample"].tolist()==main_tp[frame[scene[first]]].tolist()
    assert trials["sample_end"].tolist()==main_tp[frame[scene[last]]].tolist()
    assert trials["shift"].tolist()==[0,2,2,2,2,1,1,1,4,4,5,5]
    assert trials["valid"].tolist()==[1,1,1,1,0,1,1,0,1,1,1,1]
    assert trials["dropped"].tolist()==[0]*4+[1]+[0]*7 and trials["repeated"].tolist()==[0]*7+[3]+[0]*4

    #If the synchronisation put the stimulus in a wrong place, only the shift is different: the start is read on the barcode
    for stored in [1500+5, 1500+130, 1500-62]:
        moved = detect_trials(show_osr(reM, altered, stored=stored)[0], "ommited_stimulus", marker)
        assert moved["shift"].tolist()==(trials["shift"]+1500-stored).tolist() and moved.drop(columns="shift").equals(trials.drop(columns="shift"))

    #A level that was not read well does not change the trials, but a marker that does not follow the stimulus is not accepted
    signals = np.array(reM_osr[0]["signals"])
    signals[1560] = (signals[1560]+2)%5
    for signals, accepted in [(signals, True), (np.where(np.arange(6000)<1600, signals, 0), False), (np.zeros(6000, dtype=int), False)]:
        reM_bad = RecordMaster([(reM[0]["main_tp"], DataChunk(signals, idx=0, group="sync"))])
        reM_bad["ommited_stimulus"] = reM_osr[0]._data_dict["ommited_stimulus"][0]
        try:
            assert detect_trials(reM_bad, "ommited_stimulus", marker).equals(trials) and accepted
        except ValueError:
            assert not accepted


def add_one_spike_per_trial(reM_stim, phy_dict, sample):
    """The cluster 2 fires once in each trial, and the cluster 5 never during the stimulus."""
    n = len(sample)
    phy_dict = {**phy_dict, "spike_times":np.append(np.sort(sample), 40)[:,None], "spike_clusters":np.append(np.full(n, 2), 5),
                "spike_templates":np.append(np.full(n, 2), 5)[:,None], "amplitudes":np.ones((n+1,1), dtype=np.float32)}
    add_spikes(reM_stim, phy_dict, GOOD, {"record_id":"test"})


def test_chirp_trials():
    reM, phy_dict = make_record()
    main_tp = np.array(reM[0]["main_tp"])
    #Four repeats of 60 frames of background, 100 of sweep and 40 of background, where the marker has one step per image change
    change  = np.tile(np.append(np.append(1, np.zeros(59, dtype=int)), np.append(np.ones(101, dtype=int), np.zeros(39, dtype=int))), 4)
    screen  = np.cumsum(change).astype(float)
    altered = {200+80:3,                               #In the second repeat an image stays for 3 frames more
               400+80:1, 400+81:-1,                    #In the third one an image is replaced by the one before
               **{600+i:1 for i in range(70, 110, 2)}, #In the fourth one the computer is too slow for 40 frames
               **{601+i:-1 for i in range(70, 110, 2)}}
    reM_am, marker, frame = show(reM, "chirp_am", screen, np.cumsum(change)%5, altered, n_repeat=4)
    trials = detect_trials(reM_am, "chirp_am", marker)
    assert trials["sample"].tolist()==main_tp[frame[[0,200,400,600]]].tolist() and trials["sample_end"].tolist()==main_tp[frame[[200,400,600,800]]].tolist()
    assert trials["shift"].tolist()==[0,0,3,3] and trials["repeat"].tolist()==[1,2,3,4]
    assert trials["repeated"].tolist()==[0,3,1,20] and trials["dropped"].tolist()==[0,0,1,20] and trials["valid"].tolist()==[1,0,1,0]

    #The cell fires when the image 150 of each repeat comes
    add_one_spike_per_trial(reM_am, phy_dict, main_tp[frame[[150,350,550,750]]]+100)
    before = get_stim_spike_counts(reM_am, "chirp_am")["spike_counts"]
    assert np.flatnonzero(before[:,0]).tolist()==[150,353,553,753]
    add_events(reM_am, TRIALS["chirp_am"], trials)
    after = get_stim_spike_counts(save_and_load(reM_am), "chirp_am")
    assert np.array_equal(after["stim_inten"], np.append(screen[:200], screen[400:600]))
    assert after["spike_counts"].shape==(400,2) and np.flatnonzero(after["spike_counts"][:,0]).tolist()==[150,350]


def test_gratings_trials():
    reM, phy_dict = make_record()
    main_tp = np.array(reM[0]["main_tp"])
    #Two repeats of 8 gratings of 40 frames, each followed by 10 frames of gray. The marker has one step per grating and one per gray.
    kinds   = [(53., d, f) for d in (0., 90.) for f in (2.5, 5.)] + [(347., d, f) for d in (0., 90.) for f in (.4, .8)]
    screen  = np.concatenate([np.repeat([k, (0, 0, 0)], [40, 10], axis=0) for k in kinds*2])
    levels  = np.repeat(np.arange(32)%5, [40, 10]*16)
    altered = {99:1, 100:-1, #The first image of the third grating is replaced by gray
               210:3}        #An image of the fifth one stays for 3 frames more
    reM_gr, marker, frame = show(reM, "moving_gratings", screen, levels, altered)
    trials = detect_trials(reM_gr, "moving_gratings", marker)
    begin  = np.arange(16)*50
    assert trials["sample"].tolist()==main_tp[frame[begin]].tolist() and trials["sample_end"].tolist()==main_tp[frame[begin+40]].tolist()
    assert [tuple(k) for k in trials[["period","direction","frequency"]].to_numpy()]==kinds*2 and trials["repeat"].tolist()==[1]*8+[2]*8
    assert trials["shift"].tolist()==[0,0,1,0,0]+[3]*11
    assert trials["dropped"].tolist()==[0,0,1]+[0]*13 and trials["repeated"].tolist()==[0]*4+[3]+[0]*11
    assert trials["valid"].tolist()==[1]*4+[0]+[1]*11

    #The marker is the same every 5 gratings: only the barcode tells that the stimulus is in the wrong place
    moved = detect_trials(show(reM, "moving_gratings", screen, levels, altered, stored=1500+250)[0], "moving_gratings", marker)
    assert moved["shift"].tolist()==(trials["shift"]-250).tolist() and moved.drop(columns="shift").equals(trials.drop(columns="shift"))

    #The cell fires 10 frames after the start of each grating. All the gratings are used.
    add_one_spike_per_trial(reM_gr, phy_dict, trials["sample"].to_numpy()+10*500+100)
    add_events(reM_gr, TRIALS["moving_gratings"], trials)
    reM_gr = save_and_load(reM_gr)
    after  = get_stim_spike_counts(reM_gr, "moving_gratings")
    assert np.array_equal(after["stim_inten"], screen) and np.flatnonzero(after["spike_counts"][:,0]).tolist()==(begin+10).tolist()
    assert get_events(reM_gr, "gratings_trials")["frequency"].tolist()==[k[2] for i, k in enumerate(kinds*2) if i!=4]


def test_osr_responses():
    reM, phy_dict = make_record()
    reM_osr, marker = show_osr(reM, {10:2, 13:1})[:2] #10 is a gap between flashes, 13 an interval
    trials = detect_trials(reM_osr, "ommited_stimulus", marker)
    assert trials["valid"].tolist().count(0)==1
    #The cell fires 100 samples after the start of the last flash, and twice in the tenth frame after it
    end   = trials["sample_end"].to_numpy()
    times = np.sort(np.concatenate([end-3*500+100, end+9*500, end+9*500+250]))
    n     = len(times)
    phy_dict.update(spike_times=np.append(times, 40)[:,None], spike_clusters=np.append(np.full(n, 2), 5), spike_templates=np.append(np.full(n, 2), 5)[:,None],
                    amplitudes=np.ones((n+1,1), dtype=np.float32))
    add_spikes(reM_osr, phy_dict, GOOD, {"record_id":"test"})
    add_events(reM_osr, "osr_trials", trials)
    reM_osr   = save_and_load(reM_osr)
    responses = get_osr_responses(reM_osr, 2)
    assert sorted(responses)==[(1,-1),(1,1),(2,-1),(2,1),(3,-1),(3,1)]
    for (n_flashes, polarity), resp in responses.items():
        good = trials[(trials["n_flashes"]==n_flashes) & (trials["polarity"]==polarity) & (trials["valid"]==1)]
        assert resp["counts"].shape==(len(good), 20+5*n_flashes-2+40)
        assert np.allclose(np.array(resp["raster"]), np.array([-1400, 4500, 4750])/30000)
        expected = np.zeros(resp["counts"].shape[1])
        expected[[-43,-31]] = [1,2]
        assert np.all(resp["counts"]==expected)
        assert np.allclose(resp["time"][[-40,-1]], np.array([.5,39.5])*500/30000)
    axes = plot_osr(reM_osr, 2)
    plt.gcf().canvas.draw()
    late = np.sum((trials["shift"]!=0) & (trials["valid"]==1))
    assert len(axes)==3 and axes[0].get_title()=="OSR, 11 trains, 1 discarded, "+str(late)+" realigned to the frames shown"
    assert [t.get_text() for ax in axes for t in ax.texts if t.get_text().startswith("n=")]==["n=1"]
    plot_osr(reM_osr, 5) #A cell without spikes in the stimulus
    plt.gcf().canvas.draw()
    plt.close("all")


def test_waveforms():
    reM, phy_dict = make_record()
    rng   = np.random.default_rng(1)
    waves = [[rng.random((n,82)) for n in (30,40)], [rng.random((n,82)) for n in (50,1)]]
    add_waveforms(reM, GOOD, waves, ["before", "after"], np.arange(82)/30-41/30, unit="microvolt")
    reM = save_and_load(reM)
    for cluster, cell in zip(GOOD, waves):
        time, found = get_waveforms(reM, cluster)
        assert list(found)==["before", "after"] and np.allclose(time, np.arange(82)/30-41/30)
        for (mean, std, n), w in zip(found.values(), cell):
            assert n==len(w) and np.allclose(mean, w.mean(axis=0), atol=1e-6) and np.allclose(std, w.std(axis=0), atol=1e-6)
    plot_waveforms(reM, 5)
    plt.close("all")


if __name__=="__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)

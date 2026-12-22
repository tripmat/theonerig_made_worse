"""
Make reM_simulated_ephy.h5, the record used in the README to show how to pipe single spikes, saccades, blinks and trials.
It has the streams of a real in vivo record, but everything is simulated: the movements of the pupil, the spike templates
and the responses of the three cells are invented. Run it from the root of the repository:

    python files/simulated_ephy/make_reM.py
"""
from pathlib import Path

import numpy as np

from theonerig.core import DataChunk, RecordMaster, export_record
from theonerig.events import add_events, add_spikes, detect_blinks, detect_saccades, detect_trials
from theonerig.utils import spike_to_dataChunk

rng = np.random.default_rng(1)

#One row per frame of the screen, at 60Hz. All the times are in samples, 30000 per second.
n_frame = 30000
main_tp = 1200+500*np.arange(n_frame)
signals = np.zeros(n_frame, dtype=int) #Marker read by the photodiode, here only during the omitted stimulus

#Stimuli: 3 minutes of checkerboard, then 10 repeats of the chirp (dark, bright, dark, and an increasing contrast)
checkerboard = DataChunk(rng.choice(np.array([0,255], dtype=np.uint8), (10800,12,16)), idx=600, group="stim")
checkerboard.attrs.update(name="checkerboard", md5="simulated", refresh_rate=60)
sine     = 127+np.arange(600)/600*127*np.sin(2*np.pi*1.5*np.arange(600)/60)
chirp_am = np.concatenate([np.repeat([0,255,0], 120), np.round(sine), np.repeat(127, 60)])
chirp_am = DataChunk(np.tile(chirp_am, 10), idx=12000, group="stim")
chirp_am.attrs.update(name="chirp_am", md5="simulated", n_repeat=10, tSteadyON_s=2., tSteadyOFF_s=2., contrast_frequency=1.5)

#Then the omitted stimulus: 10 times the trains of 1, 2, 5 and 10 flashes, ON in a dark background and after that OFF in a bright
#one. The marker changes at each scene, which is a flash, a gap, or the background between two trains.
scene  = np.array([0]+[255,0]*180+[255]+[0,255]*180, dtype=np.uint8)
level  = np.arange(len(scene))%5
frames = np.array(([120]+[f for n in [1,2,5,10] for f in [3,2]*(n-1)+[3,62]]*10)*2) #Number of frames of each scene
shown  = frames.copy()
shown[433] += 2 #The screen holds the background after the 8th OFF train for 2 frames more: all that follows is late
shown[444] += 1 #The third flash of the 11th OFF train is too long
ommited_stimulus = DataChunk(np.repeat(scene, frames), idx=22900, group="stim") #The sequence stored is the planned one
ommited_stimulus.attrs.update(name="ommited_stimulus", md5="simulated", refresh_rate=60, first_frame_id=24)
barcode = rng.integers(0, 5, 24) #Shown before the stimulus
signals[22900-24:22900]         = barcode
signals[ommited_stimulus.slice] = np.repeat(level, shown)[:len(ommited_stimulus)]

reM = RecordMaster([(DataChunk(main_tp, idx=0, group="sync"), DataChunk(signals, idx=0, group="sync"))])
reM["checkerboard"], reM["chirp_am"], reM["ommited_stimulus"] = checkerboard, chirp_am, ommited_stimulus
add_events(reM, "osr_trials", detect_trials(reM, "ommited_stimulus", np.append(barcode, np.repeat(level, frames))))

#Ellipses of the pupil (center, axes and angle) in a camera at 30 frames per second. The eye jumps in a saccade, and the pupil is
#not found (0) in a blink, in which the eye can close several times. The last three blinks come too close to another one.
cam_tp   = np.arange(0, main_tp[-1], 1000)
ellipses = np.tile([160.,120.,60.,56.,0.], (len(cam_tp),1))
ellipses[:,:2] += rng.normal(0, .3, (len(cam_tp),2))
onsets   = np.round(30*(np.arange(5, 375, 6)+rng.uniform(-1, 1, 62))).astype(int)
is_blink = rng.permutation(62)<30
for frame in onsets[~is_blink]:
    side = np.sign(160-ellipses[frame,0])
    ellipses[frame:,:2] += [side*rng.uniform(8, 16), rng.uniform(-2, 2)]
for frame in np.append(onsets[is_blink], onsets[is_blink][:3]+27):
    for _ in range(rng.integers(1, 5)):
        ellipses[frame:frame+rng.integers(1, 3)] = 0
        frame += rng.integers(4, 6)

saccades = detect_saccades(ellipses, 30)
saccades["valid"] = 1
saccades.loc[[5,20], "valid"] = 0 #As if they were discarded after a check on the video
blinks = detect_blinks(ellipses, 30)
add_events(reM, "saccades", saccades, cam_tp)
add_events(reM, "blinks", blinks, cam_tp)
eye_tracking = np.round(ellipses, 1)[np.searchsorted(cam_tp, main_tp, side="right")-1] #At the frame rate of the record
reM["eye_tracking"] = DataChunk(eye_tracking, idx=0, group="data")

#Cells: they filter the light in time and in space, and fire a burst after the saccades and the blinks
light = np.zeros((n_frame,12,16))
light[checkerboard.slice] = checkerboard/127.5-1
light[chirp_am.slice]     = chirp_am[:,None,None]/127.5-1
light[ommited_stimulus.slice] = np.repeat(scene, shown)[:len(ommited_stimulus),None,None]/127.5-1
lag    = np.arange(16)
kernel = np.exp(-(lag-4)**2/3)-.6*np.exp(-(lag-8)**2/8)
y, x   = np.mgrid[:12,:16]
ms     = np.arange(main_tp[0], main_tp[-1], 30) #One value every ms

#For each cluster: position and sign of the receptive field, spikes/s at rest, and spikes/s added after a saccade, the start and the end of a blink
spike_times = {}
cells = {3:(4,4,1,12,0,0,90), 8:(6,9,-1,15,60,110,0), 21:(8,12,1,8,90,0,30)}
for cluster, (row, col, sign, rest, after_saccade, after_start, after_end) in cells.items():
    space = np.exp(-((y-row)**2+(x-col)**2)/2)
    drive = np.convolve((light*space/space.sum()).sum(axis=(1,2)), sign*kernel)[:n_frame]
    rate  = np.clip(rest+30*drive, 0, None)[np.searchsorted(main_tp, ms, side="right")-1]
    for times, peak in [(cam_tp[saccades["camera_frame"]], after_saccade), (cam_tp[blinks["camera_frame"]], after_start),
                        (cam_tp[blinks["camera_frame_end"]], after_end)]:
        for time in times:
            rate += peak*np.exp(-((ms-time)/30000-.08)**2/2/.02**2)
    times = ms[rng.random(len(ms))<rate/1000]
    times = times+rng.integers(0, 30, len(times))
    spike_times[cluster] = times[np.diff(times, prepend=-100)>60] #Refractory period of 2ms

#What Kilosort and phy would give: a silicon probe with 4 shanks of 8 channels, and one template per cell
channels  = np.array([(200*shank+20*(i%2), 20*i) for shank in range(4) for i in range(8)], dtype=float)
t         = np.arange(82)-41
wave      = .35*np.exp(-(t-10)**2/98)-np.exp(-t**2/18)
templates = np.array([.8*wave[:,None]*np.exp(-np.hypot(*(channels-channels[best]).T)/25) for best in [2,13,28]], dtype=np.float32)
index     = np.repeat(np.arange(3), [len(times) for times in spike_times.values()])
phy_dict  = {"spike_times":np.concatenate(list(spike_times.values())), "spike_clusters":np.array(list(spike_times))[index],
             "spike_templates":index, "amplitudes":rng.normal(20, 2, len(index)), "templates":templates,
             "channel_map":np.arange(32)[:,None], "channel_positions":channels}

reM["S_matrix"] = spike_to_dataChunk(spike_times, reM[0]["main_tp"])
add_spikes(reM, phy_dict, list(spike_times), {"record_id":"simulated", "record_name":"simulated_ephy", "condition":"simulated",
                                              "date":"", "project":"README", "From_Lab_Book":["Everything in this record is simulated"]})
export_record(str(Path(__file__).with_name("reM_simulated_ephy.h5")), reM)

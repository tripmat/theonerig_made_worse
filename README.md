# Theonerig
> Theonerig (read 'the one rig') is a package to align and filter datastreams acquired with different timings, to facilitate further processing pipeline.


## Install

So far there is no easy install, just clone the folder form github and within the folder install it with pip. We also recommend you to create an environment with conda:

`conda create -n tor` python=3.6<br>
`activate tor` for windows or `source activate tor` for linux/mac<br>
`pip install packaging`<br>
`pip install -e .`<br>

Later we will put it on pip so you can install it with `pip install theonerig`

## How to use

Some example data are located in the "files" folder. We are gonna use data from the subfolder "vivo_2p", acquired by the Asari Lab @ EMBL Rome.<br><br>The main idea behind this library is to use a main timeserie to synchronize other data streams from various source. Once done, it allows easy slicing of the data and apply to it any processing.

### Slicing made easy

An experiment is stored in a Record_Master object (called here reM): Each row shows a stream of data aligned to "main_tp". <br><br>Data can be sparse, meaning that you don't necessarly possess data of each row for the total duration of the record, and can be in multiple chuncks.

```
reM.plot()
```


![png](docs/images/output_8_0.png)


Now that we have such dataset, we will use the second main feature of this package, the Data_Pipe. With it, we choose at its creation which rows we want to obtain. In that case, we take "checkerboard" which is a matrix of the stimulus values , the "S_matrix" which is the response of neurons extracted from calcium imaging, and "eye_tracking" to take in account the mouse eye position to compute the response.

```
pipe = Data_Pipe(reM, ["checkerboard", "S_matrix", "eye_tracking"])
```

Now that the pipe is defined, we can use aritmetic and logic operations to choose which part of the record we want data from:

```
pipe += "checkerboard" #Add part of the data where checkerboard is present
reM.plot()
pipe.plot()
```


![png](docs/images/output_12_0.png)


```
pipe[0]["S_matrix"].shape
```




    (36000, 2)



```
#Select all cell responses where there is no stimulus

pipe += "S_matrix" 
pipe -= "stim" #use the fact that data are within a class [sync, data, stim, cell] to filter them all at the same time
reM.plot()
pipe.plot()
```


![png](docs/images/output_14_0.png)


```
#Select all cell responses where there is a stimulus. Note the darkness stimulus longer 
#than the corresponding S_matrix

pipe += "S_matrix" #Add all the chuncks of data where there is an S_matrix
pipe &= "stim" #use the fact that data are within a class [sync, data, stim, cell] to filter them all at the same time
reM.plot()
pipe.plot()
```


![png](docs/images/output_15_0.png)


Then, the pipe can be iterated and return each separated chunk of data as a dictionnary containg each data selected

```
print(pipe[0].keys())
for data_dict in pipe:
    print(data_dict["checkerboard"].shape, data_dict["S_matrix"].shape, data_dict["eye_tracking"].shape)
```

    dict_keys(['checkerboard', 'S_matrix', 'eye_tracking'])
    (23303, 15, 20) (23303, 2) (23303, 5)
    (36000, 15, 20) (36000, 2) (36000, 5)
    (36000, 15, 20) (36000, 2) (36000, 5)
    (40800, 15, 20) (40800, 2) (40800, 5)
    (10200, 15, 20) (10200, 2) (10200, 5)
    (8680, 15, 20) (8680, 2) (8680, 5)
    (18000, 15, 20) (18000, 2) (18000, 5)
    

Note here the checkerboard. We possess actual data for only one chunk, but because default values are set for each dataset, the pipe is able to return a dataset for each part of the record. This allows to easily workaround records with missing data without crashing.

### Single spikes, saccades and blinks

The `S_matrix` counts the spikes in each frame of `main_tp`. With the functions of `theonerig.events`, an electrophysiology record can also keep the exact time of every spike, saccade and blink. They are stored on the row of the frame in which they happen, and the value is their time, in samples, on the clock of `main_tp`. This way they are sliced with a Data_Pipe like any other stream, without losing precision.

| Stream | What a row (one frame) contains | If empty |
|---|---|---|
| `spike_times` | Time of each spike, one per column | -1 |
| `spike_clusters` | Cluster of the same spikes | -1 |
| `spike_templates`, `spike_amplitudes` | Kilosort template and amplitude of the same spikes | -1 |
| `saccades` | The saccade that starts in this frame: time (`sample`), direction (`dx`, `dy`), amplitude, speed... | 0 |
| `blinks` | The blink that starts in this frame: time of the first and of the last camera frame without pupil (`sample`, `sample_end`), number of closures... | 0 |
| `osr_trials`, `gratings_trials`, `am_trials`, `fm_trials` | The trial of a stimulus that starts in this frame: time when it was really shown (`sample`, `sample_end`), type of trial, and if it was shown as planned | 0 |

The examples use the record in the subfolder "simulated_ephy" of "files". Everything in it is simulated, including the responses of the cells. To use your own record, change the path and the cluster.

```
import matplotlib.pyplot as plt
import numpy as np
from theonerig.core import *
from theonerig.events import *
from theonerig.plotting import *
from theonerig.processing import *

reM     = import_record("files/simulated_ephy/reM_simulated_ephy.h5")
cluster = 8
```

#### Pipe the spikes with a stimulus

A pipe returns the spikes of all the clusters. `spike_times` and `spike_clusters` have the same shape, so the second one selects the spikes of a cell in the first one:

```
pipe  = Data_Pipe(reM, ["main_tp", "chirp_am", "spike_times", "spike_clusters"])
pipe += "chirp_am"
data  = pipe[0]

spikes = data["spike_times"][data["spike_clusters"]==cluster] #In order of time
print(data["spike_times"].shape, spikes.shape)
```

    (10200, 8) (2941,)
    

`event_raster` aligns them to a list of times, here the start of each of the 10 repeats of the chirp:

```
n_frame = len(data["chirp_am"])//10 #Number of frames in a repeat
raster  = event_raster(spikes, data["main_tp"][::n_frame], before=0, after=n_frame/60)

fig, (ax_stim, ax_raster) = plt.subplots(2, 1, sharex=True, figsize=(9,4), gridspec_kw={"height_ratios":[1,3]})
ax_stim.plot(np.arange(n_frame)/60, data["chirp_am"][:n_frame], color="black")
ax_stim.set(ylabel="Intensity")
ax_raster.eventplot(raster, colors="black", linewidths=.6)
ax_raster.set(xlabel="Time (s)", ylabel="Repeat")
plt.show()
```


![png](docs/images/output_28_0.png)


The number of spikes in each row is what the `S_matrix` contains, so the analyses based on it can start from the single spikes. For instance a STA:

```
pipe  = Data_Pipe(reM, ["checkerboard", "spike_clusters"])
pipe += "checkerboard"
data  = pipe[0]

counts = np.sum(data["spike_clusters"]==cluster, axis=1, keepdims=True) #The column of this cell in the S_matrix
sta    = process_sta_batch(data["checkerboard"], counts, Hw=16, Fw=0)   #Careful, it sets the first Hw counts to 0
plot_2d_sta(sta[0])
plt.show()
```


![png](docs/images/output_30_0.png)


`get_stim_spike_counts(reM, "checkerboard")` returns the stimulus and these counts for all the good clusters at once.

#### Pipe the saccades and the blinks

They are piped in the same way. The rows without an event are 0, and the names of the columns are in the attributes:

```
pipe  = Data_Pipe(reM, ["saccades", "blinks"])
pipe += "checkerboard"
data  = pipe[0]

saccades = data["saccades"][data["saccades"][:,0]>0] #Only the rows with a saccade
print(saccades.shape)
print(data["saccades"].attrs["columns"])
```

    (17, 8)
    ['sample', 'camera_frame', 'dx', 'dy', 'amplitude', 'speed', 'snr', 'valid']
    

`get_events` does it for the whole record. It returns a dataframe with one row per event, and adds the stimulus that was on the screen. The events with 0 in the column `valid` are left out: the saccades discarded after a check on the video, and the blinks that are not isolated (the eye has to stay open for 1s before and after).

```
saccades = get_events(reM, "saccades")
blinks   = get_events(reM, "blinks")
print(blinks[["frame", "sample", "sample_end", "closures", "stimulus"]].head())
```

       frame   sample  sample_end  closures      stimulus
    0   3855  1929000     1938000         3  checkerboard
    1   4197  2100000     2110000         3  checkerboard
    2   4599  2301000     2302000         1  checkerboard
    3   5003  2503000     2513000         3  checkerboard
    4   5637  2820000     2833000         4  checkerboard
    

To plot the response to the saccades, take all the spikes of the cell with `get_spikes`, because a pipe does not have the ones outside of the selected stimulus:

```
raster = event_raster(get_spikes(reM, cluster), saccades["sample"], before=.5, after=.5)
time, mean, sem = event_psth(raster, before=.5, after=.5, bin_s=.02)

fig, (ax_raster, ax_rate) = plt.subplots(2, 1, sharex=True, figsize=(5,5))
ax_raster.eventplot(raster, colors="black")
ax_raster.set(ylabel="Saccade")
ax_rate.fill_between(time, mean-sem, mean+sem, color="lightgray")
ax_rate.plot(time, mean, color="black")
ax_rate.set(xlabel="Time from the saccade (s)", ylabel="Spikes/s")
plt.show()
```


![png](docs/images/output_38_0.png)


`plot_eye_events` makes this plot for the saccades, for the start and for the end of the blinks. The gray areas go from the start to the end of each blink, and the colored squares are the stimulus on the screen:

```
plot_eye_events(reM, cluster)
plt.show()
```


![png](docs/images/output_40_0.png)


To use only some of the events, filter the dataframe: `saccades[saccades["stimulus"]=="checkerboard"]`. The column `frame` is the row of the event in the reM, for the streams with one value per frame. With `frame = saccades["frame"][0]`, `reM["eye_tracking"][0][frame-30:frame+30]` is the pupil in the half second before and after the first saccade.

#### Pipe the trials of a stimulus

The sequences stored in `ommited_stimulus`, `moving_gratings`, `chirp_am` and `chirp_freq_epoch` are the planned ones (`checkerboard` and `fullfield_flicker` are already corrected frame by frame). When the computer shows a frame for too long or skips one, all that follows comes at another time, and the trial where it happens is not as planned. These streams have the time when each trial was really shown, read on the marker of the photodiode:

| Stimulus | Stream | A trial is | Its columns |
|---|---|---|---|
| `ommited_stimulus` | `osr_trials` | A flash train | `n_flashes`, `polarity` (1 for ON flashes in a dark background, -1 for OFF flashes in a bright background) |
| `moving_gratings` | `gratings_trials` | A grating, without the gray screen after it | `period` (pixels), `frequency` (Hz), `direction` (degrees), as in the stream |
| `chirp_am` | `am_trials` | A repeat | |
| `chirp_freq_epoch` | `fm_trials` | A repeat | |

Only the times of the trials are corrected. The spikes must not be moved, because they are on the same clock as the saccades, the blinks and the other stimuli.

`get_events` returns the trials to use. In the record of the example the screen held the background between two trains for 2 frames too many, and later it made a flash too long. The trains that follow have a `shift`, and the one with the wrong flash (number 50) is left out:

```
trials = get_events(reM, "osr_trials")
print(trials.loc[46:52, ["frame", "sample", "sample_end", "n_flashes", "polarity", "repeat", "shift"]])
```

        frame    sample  sample_end  n_flashes  polarity  repeat  shift
    46  26905  13453700    13465200          5        -1       2      0
    47  26990  13496200    13520200         10        -1       2      0
    48  27102  13552200    13553700          1        -1       3      2
    49  27167  13584700    13588700          2        -1       3      2
    50  27323  13662700    13686700         10        -1       3      3
    51  27433  13717700    13719200          1        -1       4      3
    52  27498  13750200    13754200          2        -1       4      3
    

A trial with a `shift` can be used, because `frame`, `sample` and `sample_end` are already the real ones. To plot the responses, align the spikes to `sample` or, for the omitted stimulus, to `sample_end`, which is the end of the last flash:

```
trains = trials[(trials["n_flashes"]==5) & (trials["polarity"]==-1)] #OFF flashes in a bright background
raster = event_raster(get_spikes(reM, cluster), trains["sample_end"], before=.7, after=.7)
time, mean, sem = event_psth(raster, before=.7, after=.7, bin_s=1/60)

fig, (ax_raster, ax_rate) = plt.subplots(2, 1, sharex=True, figsize=(6,5))
ax_raster.eventplot(raster, colors="black")
ax_raster.set(ylabel="Flash train")
ax_rate.fill_between(time, mean-sem, mean+sem, color="lightgray")
ax_rate.plot(time, mean, color="black")
ax_rate.set(xlabel="Time from the end of the last flash (s)", ylabel="Spikes/s")
plt.show()
```


![png](docs/images/output_49_0.png)


`plot_osr` makes this plot for all the trains. The two strips of each row are the screen, and `n=9` tells that one train was left out:

```
plot_osr(reM, cluster)
plt.show()
```


![png](docs/images/output_51_0.png)


To cut the `S_matrix`, or another stream with one value per frame, pipe the trials with it. The rows where no trial starts are 0:

```
pipe  = Data_Pipe(reM, ["S_matrix", "osr_trials"])
pipe += "ommited_stimulus"
data  = pipe[0]

valid  = data["osr_trials"].attrs["columns"].index("valid")
starts = np.flatnonzero(data["osr_trials"][:,valid]==1) #Rows where a train to use starts
counts = np.array([data["S_matrix"][start-20:start+60] for start in starts])
print(counts.shape) #Trains, frames and cells
```

    (79, 80, 3)
    

| Column of all the trials | Meaning |
|---|---|
| `frame` | Row of the reM where the trial starts. It is added by `get_events` |
| `sample`, `sample_end` | Time of the first frame of the trial, and of the first frame after it. For a flash train, `sample_end` is the end of the last flash |
| `repeat` | Rank of the trial among the identical ones, from 1 |
| `shift` | Number of frames between the planned position of the trial and the real one |
| `repeated`, `dropped` | Number of frames repeated, and of images dropped, during the trial |
| `valid` | 0 for the trials to discard: the flash trains that are not exactly as planned, and the trials of the other stimuli with more than one frame repeated or more than one image dropped |

`get_osr_responses(reM, cluster)` returns the spikes of a cell in all the flash trains to use, from 20 frames before the first flash to 40 frames after the last one.

#### Recap of all the cells

`plot_recap_from_reM(reM, "cell_summary.pdf")` writes the recap pdf, with one page per good cluster. It only needs the reM, and computes all the responses from the single spikes, in the trials to use and at the time they were really shown if the reM has them. The saccades and blinks, the omitted stimulus (if the reM has `osr_trials`) and the raw waveforms (saved with `add_waveforms`, useful when two records are sorted together) are added to the page.

#### Good to know

- These streams cover the whole record, so `pipe += "saccades"` selects everything. Select a stimulus, then look for the events inside it.
- A pipe returns all the events, `get_events` only the valid ones. Use `get_events(reM, "blinks", valid_only=False)` for all of them.
- `spike_clusters` also has the spikes of other clusters that share a template with the good ones, because the plot of the amplitudes needs them. `get_spikes(reM)` returns a dictionary with the good clusters only.
- The times are in samples, 30000 per second. If yours are different, give `sampling_rate` to `add_spikes` and `event_raster`.
- The h5 file can also be read without theonerig. In MATLAB, `h5read(path, '/0/osr_trials/0')` gives one column per frame, with zeros where no flash train starts, and the attribute `columns` has the names of the rows.
- Older records do not have these streams. `reM[0].keys()` lists the ones in a record.

#### Add them to your record

In the synchronisation notebook, once the `S_matrix` is in the reM:

```
from theonerig.events import *
from theonerig.synchro.extracting import unpack_stim_npy

add_spikes(reM, phy_dict, good_clusters, title_dict) #The same variables as for the recap plot

saccades = detect_saccades(ellipses, fps)
saccades["valid"] = 1
saccades.loc[[5,20], "valid"] = 0 #The ones that are not saccades in the video
add_events(reM, "saccades", saccades, cam_tp)

blinks = detect_blinks(ellipses, fps) #It has the column valid, with 1 for the isolated blinks
blinks.loc[[12,13], "valid"] = 0 #The ones during grooming
add_events(reM, "blinks", blinks, cam_tp)

for stim_name, name in TRIALS.items(): #The trials at the time they were really shown
    if stim_name in reM[0].keys():
        marker = unpack_stim_npy(stim_folder, reM[stim_name][0].attrs["md5"])[1]
        add_events(reM, name, detect_trials(reM, stim_name, marker))
```

`ellipses` is the pupil in each frame of the camera (x, y, two axes and angle), with 0 when it is not found, `fps` is the frame rate of the camera, and `cam_tp` the time of each camera frame on the clock of `main_tp`. Always check the events on the video: a movement of the lids can pass for a saccade. Check also that `cam_tp` has one time per frame of the video, because a missing one shifts all the events that follow.

`stim_folder` is the folder with the npy files of the stimuli. `detect_trials` stops with an error if the marker does not follow the sequence. If all the trials of a stimulus have the same large `shift`, the synchronisation put it in a wrong place: `find_stim_start` gives the real one, read on the barcode shown before the stimulus.

# Export your synchronise records or import the records of your friends

Once the reM is in its final state, export it as such

```
export_record("path/for/my/record/reM_coolname.h5", reM)
```

As you can see, the record is in a .h5 format, so it can be explored and imported with any other H5 solution.<br> But the best way is still to open it with theonerig!

```
import_record("path/for/my/record/reM_coolname.h5")
```

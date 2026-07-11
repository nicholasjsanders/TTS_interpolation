# Blended TTS stimuli creation for perceptual experiments

This code allows you to run Matcha-TTS (a TTS architecture developed by Shivam Mehta et al. at KTH Royal Institure of Technology) to generate blended TTS stimuli for perceptual experiments. See our abstract at LabPhon20 for more information on the method (add link).

You can follow the instructions below to run it on the terminal, or use the Jupyter notebook available in the repository. The following instructions have been tested on a MacBook laptop only (run on CPU).

## Installation

1. Install conda
Follow instructions [on this link](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html). 

2. Create an environment (suggested but optional)

```
conda create -n matcha-tts python=3.10 -y
conda activate matcha-tts
```

2. Install Matcha TTS using pip

```bash
git clone https://github.com/nicholasjsanders/TTS_interpolation.git
cd TTS_interpolation
pip install -e .
```

3. (For MacBook) Install espeak with brew

```bash
brew install espeak-ng
```

(For Linux) Follow the steps [here](https://github.com/espeak-ng/espeak-ng/blob/master/docs/guide.md)

4. Run matcha-tts to download the TTS model (with the modified path to your espeak-ng path)

```bash
export PHONEMIZER_ESPEAK_LIBRARY="/opt/homebrew/Cellar/espeak-ng/1.52.0/lib/libespeak-ng.dylib"
export ESPEAK_DATA_PATH="/opt/homebrew/Cellar/espeak-ng/1.52.0/share/espeak-ng-data"
matcha-tts --text "hello"
```
This step should tell you where the models are downloaded. You can copy them to the folder or provide the full path

5. (If in a MacBook) Modify espeak path to your laptop's path in obtain_stimuli.sh
(If in a Linux) Comment out the EXPORT espeak paths

6. (If in a MacBook) Export paths for espeak-ng, e.g.:

```bash
export PHONEMIZER_ESPEAK_LIBRARY="/opt/homebrew/Cellar/espeak-ng/1.52.0/lib/libespeak-ng.dylib"
export ESPEAK_DATA_PATH="/opt/homebrew/Cellar/espeak-ng/1.52.0/share/espeak-ng-data"
```

7. Run phonemize_ganong.py to obtain the pronunciation of the words you want

```bash
python phonemize_ganong.py --input_file <TEXT_INPUT_FILE, e.g. ganong_words.txt>
```

8. In the output of phonemize_ganong.py (e.g. phonemes_output.json), add the pronunciation of the fake word as a list. An example of how it should look like:

```text
{
    "couch": "kˈaʊtʃ",
    "tarp": "tˈɑːɹp",
    "kiss": "kˈɪs",
    "gift": "ɡˈɪft"
}  
```
Afterwards, you can manually modify the file to contain minimal pairs and store it as such:
```text
{
    "couch": ["kˈaʊtʃ", "gˈaʊtʃ"],
    "tarp": ["tˈɑːɹp", "dˈɑːɹp"],
    "kiss": ["kˈɪs", "gˈɪs"],
    "gift": ["ɡˈɪft", "kˈɪft"]
}
```

9. Run synthesize_ganong.py to obtain the output stimuli

```bash
python synthesize_ganong.py --matcha-checkpoint <PATH TO MATCHA MODEL> --hifigan-checkpoint <PATH TO HIFIGAN MODEL>
```

## Citation information

If you use our code, you can cite our work as below:

```text
@inproceedings{sanchez2026labphon,
  title={{Examining text-to-speech blended stimuli for perception experiments: The Ganong effect}},
  author={Sanchez, Ariadna and Sanders, Nicholas and Steffman, Jeremy},
  booktitle={LabPhon20},
  year={2026}
}
```

And you can also cite Matcha-TTS as below:

```text
@inproceedings{mehta2024matcha,
  title={Matcha-{TTS}: A fast {TTS} architecture with conditional flow matching},
  author={Mehta, Shivam and Tu, Ruibo and Beskow, Jonas and Sz{\'e}kely, {\'E}va and Henter, Gustav Eje},
  booktitle={Proc. ICASSP},
  year={2024}
}
```

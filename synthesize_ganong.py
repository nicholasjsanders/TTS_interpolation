import datetime as dt
from pathlib import Path
import json

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

# Hifigan imports
from matcha.hifigan.config import v1
from matcha.hifigan.denoiser import Denoiser
from matcha.hifigan.env import AttrDict
from matcha.hifigan.models import Generator as HiFiGAN
# Matcha imports
from matcha.models.matcha_tts import MatchaTTS
from matcha.text import sequence_to_text, text_to_sequence, cleaned_text_to_sequence
from matcha.utils.model import denormalize
from matcha.utils.utils import get_user_data_dir, intersperse
import argparse


def load_model(checkpoint_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    model = MatchaTTS.load_from_checkpoint(checkpoint_path, map_location=device, weights_only=False)
    model.eval()
    return model


def load_vocoder(checkpoint_path):
    h = AttrDict(v1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    hifigan = HiFiGAN(h).to(device)
    hifigan.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False)['generator'])
    _ = hifigan.eval()
    hifigan.remove_weight_norm()
    return hifigan

@torch.inference_mode()
def synthesise(model, text, spks=None, temperature=1.0, n_timesteps=40, length_scale=1.0, interpolate_values=None):
    #text_processed = process_text(text)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    x_lengths = torch.tensor([text.shape[-1]],dtype=torch.long, device=device)
    start_t = dt.datetime.now()
    output = model.synthesise(
        text, 
        x_lengths,
        n_timesteps=n_timesteps,
        temperature=temperature,
        spks=spks,
        length_scale=length_scale,
        interpolate_values=interpolate_values
    )

    return output

@torch.inference_mode()
def to_waveform(mel, vocoder, denoiser):
    audio = vocoder(mel).clamp(-1, 1)
    audio = denoiser(audio.squeeze(0), strength=0.00025).cpu().squeeze()
    return audio.cpu().squeeze()
    
def save_to_folder(filename: str, output: dict, folder: str):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    #np.save(folder / f'{filename}', output['mel'].cpu().numpy())
    sf.write(folder / f'{filename}.wav', output['waveform'], 22050, 'PCM_24')


def find_diff_index(s1, s2):
    # iterate through both strings in parallel
    assert len(s1) == len(s2)
    for i, (c1, c2) in enumerate(zip(s1, s2)):
        if c1 != c2:

            return i

    print(f"WARNING: No phone differences found between {s1} and {s2}")
    return None

def generate_interpolation_tuples(json_path, steps=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tuples = []
    filenames = []
    texts = []

    for word, phones in data.items():
        print(phones)
        origin_phones, target_phones = phones
        #text_tensor = torch.tensor(intersperse(text_to_sequence(word, ['english_cleaners2'])[0], 0),dtype=torch.long, device=device)
        origin_phones = intersperse(cleaned_text_to_sequence(origin_phones), 0)
        target_phones = intersperse(cleaned_text_to_sequence(target_phones), 0)
        

        idx = find_diff_index(origin_phones, target_phones)


        target_phone = [target_phones[idx]]
        origin_phone = [origin_phones[idx]]

        weights = np.round(np.linspace(0.0, 1.0, steps), 2)

        for w in weights:
            texts.append(torch.tensor(origin_phones, dtype=torch.long, device=device))
            tuples.append((torch.Tensor([float(w)]).to(device), 
                torch.tensor(origin_phone, dtype=torch.long, device=device), 
                torch.tensor(target_phone, dtype=torch.long, device=device), 
                    idx))
            filenames.append(f"{sequence_to_text(origin_phone)}{sequence_to_text(target_phone)}_{sequence_to_text(origin_phones[idx+1:]).replace('_', '')}_{w}")
 
    
    return tuples, filenames, texts

def main(args):
    
    MATCHA_CHECKPOINT = args.matcha_checkpoint 
    HIFIGAN_CHECKPOINT = args.hifigan_checkpoint 
    OUTPUT_FOLDER = args.output_folder 

    model = load_model(MATCHA_CHECKPOINT)
    vocoder = load_vocoder(HIFIGAN_CHECKPOINT)
    denoiser = Denoiser(vocoder, mode='zeros')

    ganong_pairs_filepath = args.ganong_phoneme_pairs

    ganong_pairs, ganong_filenames, texts = generate_interpolation_tuples(ganong_pairs_filepath, steps=100)

    ## Number of ODE Solver steps
    n_timesteps = args.n_timesteps

    ## Changes to the speaking rate
    length_scale= args.length_scale

    ## Sampling temperature
    temperature = args.temperature
    outputs, rtfs = [], []
    rtfs_w = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    
    for i, ganong_tuple in enumerate(tqdm(ganong_pairs)):
        
        text = texts[i].unsqueeze(0)#cleaned_text_to_sequence(texts[i]).to(device)

        filename = ganong_filenames[i]
        output = synthesise(model, text, interpolate_values=ganong_tuple, 
            n_timesteps=n_timesteps,
            temperature=temperature,
            length_scale=length_scale) 
        output['waveform'] = to_waveform(output['mel'], vocoder, denoiser)


        ## Save the generated waveform
        save_to_folder(filename, output, OUTPUT_FOLDER)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="""
        Command-line interface for Matcha-TTS synthesis.
        
        Synthesises audio from text using a pre-trained Matcha-TTS model and HiFiGAN vocoder.
        The script is currently set up to process a single sample text. You will need to
        adapt the main loop to handle the Ganong effect interpolation based on your project's needs.
        
        Example usage:
        python synthesise_ganong.py \\
            --matcha-checkpoint /path/to/your/matcha.ckpt \\
            --hifigan-checkpoint /path/to/your/hifigan_checkpoint \\
            --output-folder ./synth_output \\
            --temperature 0.667 \\
            --length-scale 1.0
        """
    )

    parser.add_argument('--matcha-checkpoint', type=str, required=True,
        help='Path to the Matcha-TTS model checkpoint (.ckpt).')
    parser.add_argument('--hifigan-checkpoint', type=str, required=True,
        help='Path to the HiFiGAN vocoder checkpoint file.')
    parser.add_argument('--output-folder', type=str, default='synth_output',
        help='Path to the folder where synthesized audio will be saved.')
    parser.add_argument('--ganong-phoneme-pairs', type=str, default='phonemes_output.json',
        help='Path to the JSON file containing Ganong phoneme pairs for interpolation.')
    parser.add_argument('--n-timesteps', type=int, default=40,
        help='Number of ODE solver steps to use for synthesis.')
    parser.add_argument('--length-scale', type=float, default=1.0,
        help='Controls the speaking rate. Values > 1.0 are slower, < 1.0 are faster.')
    parser.add_argument('--temperature', type=float, default=0.667,
        help='Sampling temperature. Higher values result in more diverse and less predictable output.')

    args = parser.parse_args()
    main(args)

import argparse
import json
from matcha.text import text_to_sequence


def convert_words_to_phonemes(input_filepath, output_filepath):

    print(f"Reading words from: {input_filepath}")

    results = {}

    # Read input file line by line
    with open(input_filepath, 'r', encoding='utf-8') as infile:
        for i, line in enumerate(infile):
            word = line.strip().lower()


            _, phones = text_to_sequence(word, ['english_cleaners2'])
            results[word] = phones

    # Write to JSON file
    with open(output_filepath, 'w', encoding='utf-8') as outfile:
        json.dump(results, outfile, ensure_ascii=False, indent=4)

    print(f"Successfully processed file. Output saved to: {output_filepath}")


def main():
    parser = argparse.ArgumentParser(description="Convert words from a text file to their phonetic representation and save as JSON.")
    parser.add_argument("--input_file", type=str,
        help="Path to the input text file (e.g., ganong_words.txt).")
    parser.add_argument("--output_file", type=str, default="phonemes_output.json",
        help="Path for the output JSON file (e.g., phonemes_output.json).")

    args = parser.parse_args()

    convert_words_to_phonemes(args.input_file, args.output_file)


if __name__ == "__main__":
    main()

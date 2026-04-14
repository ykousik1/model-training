import os
from tokenizers import Tokenizer

def preprocess_corpus(input_dirs, output_file, tokenizer_path):
    all_text = []
    print(f"Consolidating data from {input_dirs}...")
    
    for input_dir in input_dirs:
        if not os.path.exists(input_dir):
            continue
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.endswith(".txt"):
                    with open(os.path.join(root, file), "r", encoding="utf-8") as f:
                        all_text.append(f.read())
    
    combined_text = "\n\n".join(all_text)
    
    # Basic cleaning
    print("Cleaning corpus...")
    # Normalize line endings
    combined_text = combined_text.replace("\r\n", "\n")
    # Remove duplicate sections (if any)
    lines = combined_text.split("\n")
    seen = set()
    unique_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and stripped not in seen:
            unique_lines.append(line)
            seen.add(stripped)
    
    clean_text = "\n".join(unique_lines)
    
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(clean_text)
    
    # Calculate statistics
    print(f"Saved cleaned corpus to {output_file}")
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"Final Corpus Size: {file_size_mb:.2f} MB")
    
    if os.path.exists(tokenizer_path):
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokens = tokenizer.encode(clean_text)
        print(f"Total Token Count: {len(tokens.ids):,}")

if __name__ == "__main__":
    preprocess_corpus(
        input_dirs=["data/cwe", "data/owasp"], 
        output_file="final_corpus.txt",
        tokenizer_path="pentest_tokenizer.json"
    )

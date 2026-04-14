import os
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

def train_pentest_tokenizer(corpus_path, output_path="pentest_tokenizer.json"):
    # Initialize a BPE model
    tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = Whitespace()

    # Define our pentest-specific special tokens
    special_tokens = [
        "<PAD>", "<UNK>", "<BOS>", "<EOS>", 
        "<VULN>", "<SEVERITY>", "<EXPLOIT>", 
        "<REMEDIATION>", "<SCOPE>", "<FINDING>", "<REPORT>"
    ]

    # Trainer configuration
    trainer = BpeTrainer(
        vocab_size=32000,
        show_progress=True,
        special_tokens=special_tokens
    )

    # In a real scenario, corpus_path would be your 5GB+ security text
    # For now, we assume a text file exists at corpus_path
    if os.path.exists(corpus_path):
        tokenizer.train(files=[corpus_path], trainer=trainer)
        tokenizer.save(output_path)
        print(f"Tokenizer saved to {output_path}")
    else:
        print(f"Error: Corpus file {corpus_path} not found.")

if __name__ == "__main__":
    # To run this, you'll need a sample text file. 
    # Let's create a tiny dummy one for initialization testing.
    with open("dummy_security.txt", "w") as f:
        f.write("CVE-2023-0001: SQL injection in login.php via username parameter.\n")
        f.write("The severity is CRITICAL. Manual test: ' OR 1=1 --\n")
        f.write("Vulnerability found in OWASP Top 10 A03:2021 Injection.\n")
    
    train_pentest_tokenizer("dummy_security.txt")

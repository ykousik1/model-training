import os
import requests
import re

def scrape_owasp_wstg(output_dir="data/owasp"):
    os.makedirs(output_dir, exist_ok=True)
    # Target the WSTG repository's stable version 4.2
    base_url = "https://api.github.com/repos/OWASP/wstg/contents/document/4-Web_Application_Security_Testing?ref=v4.2"
    print("Scraping OWASP WSTG v4.2 from GitHub...")
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    
    response = requests.get(base_url, headers=headers)
    if response.status_code == 200:
        contents = response.json()
        all_text = []
        
        # We look for folders like '01-Information_Gathering' inside Security Testing
        for item in contents:
            if item['type'] == 'dir':
                # List files in this category directory
                dir_response = requests.get(item['url'], headers=headers)
                if dir_response.status_code == 200:
                    files = dir_response.json()
                    for file in files:
                        if file['name'].endswith('.md') and not file['name'].startswith('README'):
                            # Fetch the raw content
                            raw_url = file['download_url']
                            file_response = requests.get(raw_url, headers=headers)
                            if file_response.status_code == 200:
                                # Simple markdown to text cleaning
                                text = file_response.text
                                # Remove markdown links: [text](url) -> text
                                text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
                                all_text.append(text)
                                print(f"  Collected {file['name']}")
        
        output_file = os.path.join(output_dir, "owasp_wstg.txt")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n\n---\n\n".join(all_text))
            
        print(f"Saved OWASP WSTG corpus to {output_file}")
        return len(all_text)
    else:
        print(f"Failed to fetch OWASP contents. Status code: {response.status_code}")
        return 0

if __name__ == "__main__":
    scrape_owasp_wstg()

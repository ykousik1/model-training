import os
import requests
import gzip
import json
import io
import argparse
from datetime import datetime

def download_nvd_year(year, output_dir="data/nvd"):
    os.makedirs(output_dir, exist_ok=True)
    url = f"https://nvd.nist.gov/feeds/json/cve/1.1/nvdcve-1.1-{year}.json.gz"
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        if response.status_code == 200:
            with gzip.GzipFile(fileobj=io.BytesIO(response.content)) as f:
                data = json.load(f)
                
            descriptions = []
            for item in data.get('CVE_Items', []):
                desc_list = item.get('cve', {}).get('description', {}).get('description_data', [])
                for desc in desc_list:
                    if desc.get('value'):
                        descriptions.append(desc['value'])
            
            output_file = os.path.join(output_dir, f"nvd_{year}.txt")
            with open(output_file, "w", encoding="utf-8") as f:
                f.write("\n".join(descriptions))
                
            print(f"  [+] Saved {len(descriptions)} CVEs for {year}")
            return len(descriptions)
        else:
            print(f"  [-] Failed {year} (HTTP {response.status_code})")
            return 0
    except Exception as e:
        print(f"  [-] Error {year}: {e}")
        return 0

def collect_all():
    current_year = datetime.now().year
    print(f"Starting FULL NVD Collection (1999 - {current_year})...")
    total = 0
    for year in range(1999, current_year + 1):
        # Skip if file already exists to save bandwidth in autonomous mode
        if os.path.exists(f"data/nvd/nvd_{year}.txt"):
            continue
        total += download_nvd_year(year)
    print(f"Collection complete. New records: {total}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    
    if args.all:
        collect_all()
    else:
        # Default behavior: collect last 2 years
        year = datetime.now().year
        download_nvd_year(year)
        download_nvd_year(year - 1)

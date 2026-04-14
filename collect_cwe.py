import os
import requests
import zipfile
import io
import xml.etree.ElementTree as ET

def download_cwe(output_dir="data/cwe"):
    os.makedirs(output_dir, exist_ok=True)
    # CWE XML version
    url = "https://cwe.mitre.org/data/xml/cwec_v4.13.xml.zip"
    print("Downloading CWE database...")
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            # The zip contains a single XML file
            xml_filename = z.namelist()[0]
            with z.open(xml_filename) as f:
                tree = ET.parse(f)
                root = tree.getroot()
        
        # Namespaces in CWE XML
        ns = {'ns': 'http://cwe.mitre.org/cwe-7'}
        
        descriptions = []
        # Find all Weakness elements
        for weakness in root.findall('.//ns:Weakness', ns):
            name = weakness.get('Name')
            desc_elem = weakness.find('ns:Description', ns)
            ext_desc_elem = weakness.find('ns:Extended_Description', ns)
            
            text = f"CWE-{weakness.get('ID')}: {name}\n"
            if desc_elem is not None and desc_elem.text:
                text += desc_elem.text + "\n"
            if ext_desc_elem is not None:
                # Extended description can have nested tags, extract all text
                ext_text = "".join(ext_desc_elem.itertext())
                text += ext_text + "\n"
            
            descriptions.append(text)
        
        output_file = os.path.join(output_dir, "cwe_descriptions.txt")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n---\n".join(descriptions))
            
        print(f"Saved {len(descriptions)} CWE descriptions to {output_file}")
        return len(descriptions)
    else:
        print(f"Failed to download CWE. Status code: {response.status_code}")
        return 0

if __name__ == "__main__":
    download_cwe()

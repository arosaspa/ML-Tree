
import requests, os, csv, sys

URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data'
OUT = 'data/mushrooms.csv'

COLUMN_NAMES = [
'class','cap-shape','cap-surface','cap-color','bruises','odor',
'gill-attachment','gill-spacing','gill-size','gill-color',
'stalk-shape','stalk-root','stalk-surface-above-ring','stalk-surface-below-ring',
'stalk-color-above-ring','stalk-color-below-ring','veil-type','veil-color',
'ring-number','ring-type','spore-print-color','population','habitat'
]

def download():
    os.makedirs('data', exist_ok=True)
    try:
        print('Downloading from UCI...')
        r = requests.get(URL, timeout=20)
        r.raise_for_status()
        text = r.text.strip().split('\n')
        rows = [line.split(',') for line in text if line.strip()!='']
        # sanity check: each row should have 23 values
        for i,row in enumerate(rows[:5]):
            if len(row)!=23:
                print('Warning: first row length', len(row))
        # write to CSV
        with open(OUT,'w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(COLUMN_NAMES)
            writer.writerows(rows)
        print(f'Wrote {len(rows)} rows to {OUT}')
    except Exception as e:
        print('Download failed:', e)
        sys.exit(1)

if __name__=='__main__':
    download()

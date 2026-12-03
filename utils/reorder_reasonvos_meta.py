import json
import shutil

src_meta_path = 'data/ReasonVOS/meta_expressions.json'
cp_meta_path = 'data/ReasonVOS/meta_expressions_origin.json'

shutil.copy2(src_meta_path, cp_meta_path)

meta = json.load(open(src_meta_path))
for video in meta['videos']:
    for idx, expression in enumerate(meta['videos'][video]['expressions']):
        expression['exp_id'] = idx
json.dump(meta, open(src_meta_path, 'w'), indent=2)

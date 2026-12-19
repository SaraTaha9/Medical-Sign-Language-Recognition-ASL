from __future__ import annotations
import csv, hashlib, json, shutil, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import cv2

OUTPUT = Path(r"C:\Users\ayati\Documents\Codex\2026-11-16\tra\outputs\dataset_Aya_ASL")
PROJECT = Path(r"C:\Users\ayati\Documents\Codex\2026-10-24\co\outputs\asl-medical")
MSASL = Path(r"C:\Users\ayati\Downloads\MS-ASL\MS-ASL")
ASL_MEDICAL_ZIP = Path(r"C:\Users\ayati\Downloads\ASL_medical.zip")
WLASL = Path(r"C:\Users\ayati\Downloads\WLASL-main\WLASL-main\start_kit")
ANN_FIELDS = ["sample_id","source_dataset","source_split","training_split","canonical_label","source_label","signer_id","source_video_id","source_video_key","source_url","clip_start_seconds","clip_end_seconds","frame_start","frame_end","source_fps","bbox_json","asset_id","media_status","quality_status","sha256","duplicate_of_sample_id","training_note"]
ASSET_FIELDS = ["asset_id","relative_path","sha256","size_bytes","width","height","frame_count","fps","source_datasets","source_refs"]

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))
def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()
def source_key(url,fallback=""):
    try:
        raw=str(url).strip()
        # Some MS-ASL metadata stores schemeless URLs such as
        # www.youtube.com/watch?v=VIDEO_ID. Parse those as network-path URLs.
        u=urlparse(raw if "://" in raw or raw.startswith("//") else "//"+raw)
        host=u.netloc.lower().split(":",1)[0]
        if host.endswith("youtube.com"):
            vid=parse_qs(u.query).get("v",[""])[0]
            if vid:return "youtube:"+vid
        if host=="youtu.be" or host.endswith(".youtu.be"):
            vid=u.path.strip("/").split("/")[0]
            if vid:return "youtube:"+vid
        if raw:return "url:"+host+u.path
    except Exception:pass
    return fallback
def decode_info(path):
    try:
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,2500,cv2.CAP_PROP_READ_TIMEOUT_MSEC,2500])
        opened=cap.isOpened()
        if opened:n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));fps=float(cap.get(cv2.CAP_PROP_FPS));ok,frame=cap.read()
        else:n=w=h=0;fps=0;ok=False
        cap.release();return bool(opened and ok),{"frame_count":n,"width":w,"height":h,"fps":fps}
    except Exception:return False,{"frame_count":0,"width":0,"height":0,"fps":0}

def main():
    if OUTPUT.exists():raise SystemExit(f"Output already exists; refusing to overwrite: {OUTPUT}")
    for p in [PROJECT,MSASL,ASL_MEDICAL_ZIP,WLASL/"WLASL_medical_candidates.json",WLASL/"raw_videos"]:
        if not p.exists():raise SystemExit(f"Missing input: {p}")
    (OUTPUT/"videos").mkdir(parents=True);(OUTPUT/"annotations").mkdir();(OUTPUT/"licenses").mkdir();(OUTPUT/"scripts").mkdir()
    annotations=[];assets=[];sha_to_asset={};asset_refs=defaultdict(list);asset_sources=defaultdict(set);sha_primary_sample={};wlasl_cache={};audit=[]
    def add_asset(path,source,ref,info=None):
        digest=sha(path)
        if digest in sha_to_asset:
            aid=sha_to_asset[digest];asset_refs[aid].append(ref);asset_sources[aid].add(source);return aid,digest,True
        aid=f"AYA{len(assets)+1:06d}";rel=Path("videos")/(aid+path.suffix.lower());dest=OUTPUT/rel;shutil.copy2(path,dest)
        if info is None:_,info=decode_info(path)
        assets.append({"asset_id":aid,"relative_path":rel.as_posix(),"sha256":digest,"size_bytes":dest.stat().st_size,"width":info.get("width",0),"height":info.get("height",0),"frame_count":info.get("frame_count",0),"fps":info.get("fps",0),"source_datasets":"","source_refs":""})
        sha_to_asset[digest]=aid;asset_refs[aid].append(ref);asset_sources[aid].add(source);return aid,digest,False
    # Existing project corpus.
    project_meta=read_csv(PROJECT/"data"/"metadata.csv")
    for r in project_meta:
        src=PROJECT/r["local_path"]
        if not src.is_file():audit.append({"source_dataset":"akasheroor_asl","source_ref":r["video_id"],"status":"missing_file","detail":r["local_path"]});continue
        aid,digest,dup=add_asset(src,"akasheroor_asl",r["video_id"]);sid="AKASL_"+r["video_id"]
        q="frame_count_mismatch" if r.get("decode_status")=="frame_count_mismatch" else "decoded_ok"
        dup_id="AKASL_"+r["duplicate_of"] if r.get("duplicate_of") else (sha_primary_sample.get(digest,"") if dup else "")
        if not sha_primary_sample.get(digest):sha_primary_sample[digest]=sid
        annotations.append({"sample_id":sid,"source_dataset":"akasheroor_asl","source_split":"unassigned","canonical_label":r["label"].strip().upper(),"source_label":r["label"],"signer_id":r.get("signer_id","unknown"),"source_video_id":r["video_id"],"source_video_key":"sha256:"+digest,"source_url":r.get("download_url",""),"source_fps":r.get("fps",""),"asset_id":aid,"media_status":"present_exact_duplicate" if dup_id else "present","quality_status":q,"sha256":digest,"duplicate_of_sample_id":dup_id,"training_note":"Exact duplicate; keep one copy for training." if dup_id else ("Review frame-count discrepancy before training." if q!="decoded_ok" else "")})
    # The 15-class medical zip is a subset of MS-ASL. Use it once, then add DIZZY from full MS-ASL.
    with zipfile.ZipFile(ASL_MEDICAL_ZIP) as z:
        for split in ("train","val","test"):
            for idx,x in enumerate(json.loads(z.read(split+".json"))):
                label=" ".join(str(x.get("clean_text",x.get("text",""))).strip().upper().split());url=x.get("url","");key=source_key(url,"ASLMED:"+str(x.get("file","")))
                annotations.append({"sample_id":f"ASLMED_{split}_{idx:05d}","source_dataset":"ASL_medical_subset_of_MS-ASL","source_split":split,"canonical_label":label,"source_label":x.get("clean_text",x.get("text","")),"signer_id":x.get("signer_id",""),"source_video_id":key.split(":",1)[-1],"source_video_key":key,"source_url":url,"clip_start_seconds":x.get("start_time",""),"clip_end_seconds":x.get("end_time",""),"frame_start":x.get("start",""),"frame_end":x.get("end",""),"source_fps":x.get("fps",""),"bbox_json":json.dumps(x.get("box",[]),separators=(",",":")),"media_status":"metadata_url_only","quality_status":"not_locally_reviewed","training_note":"Clip is referenced by URL; not included in downloaded package."})
    for split in ("train","val","test"):
        items=json.loads((MSASL/f"MSASL_{split}.json").read_text(encoding="utf-8-sig"));chosen=[x for x in items if str(x.get("text"," ")).strip().upper()=="DIZZY"]
        for idx,x in enumerate(chosen):
            url=x.get("url","");key=source_key(url,"MSASL:"+str(x.get("file","")))
            annotations.append({"sample_id":f"MSASL_DIZZY_{split}_{idx:03d}","source_dataset":"MS-ASL","source_split":split,"canonical_label":"DIZZY","source_label":x.get("text",""),"signer_id":x.get("signer_id",""),"source_video_id":key.split(":",1)[-1],"source_video_key":key,"source_url":url,"clip_start_seconds":x.get("start_time",""),"clip_end_seconds":x.get("end_time",""),"frame_start":x.get("start",""),"frame_end":x.get("end",""),"source_fps":x.get("fps",""),"bbox_json":json.dumps(x.get("box",[]),separators=(",",":")),"media_status":"metadata_url_only","quality_status":"not_locally_reviewed","training_note":"Clip is referenced by URL; not included in downloaded package."})
    # WLASL medical candidates. Copy only locally readable video streams and deduplicate by SHA-256.
    for c in json.loads((WLASL/"WLASL_medical_candidates.json").read_text(encoding="utf-8-sig")):
        label=" ".join(str(c["gloss"]).upper().split())
        for idx,x in enumerate(c.get("instances",[])):
            vid=str(x.get("video_id",""));url=x.get("url","");key=source_key(url,"WLASL:"+vid);candidates=[];direct=WLASL/"raw_videos"/(vid+".mp4")
            if direct.is_file():candidates=[direct]
            else:
                yt=key.split(":",1)[1] if key.startswith("youtube:") else ""
                if yt:candidates=sorted((WLASL/"raw_videos").glob(yt+".f*.webm"))
            chosen=None;info={};status="remote_reference_only"
            for fp in candidates:
                cache=wlasl_cache.get(str(fp))
                if cache is None:
                    if fp.suffix.lower()==".mp4" and fp.stat().st_size<500:cache=(False,{"frame_count":0,"width":0,"height":0,"fps":0},"html_error_file")
                    else:
                        ok,inf=decode_info(fp);cache=(ok,inf,"present" if ok else "unreadable_local_file")
                    wlasl_cache[str(fp)]=cache
                ok,info,status=cache
                if ok:chosen=fp;status="present";break
            sid=f"WLASL_{vid}_{label.replace(' ','_')}_{idx:02d}"
            if chosen:
                aid,digest,dup=add_asset(chosen,"WLASL",vid,info);dup_id=""
                if dup and digest in sha_primary_sample:
                    prior=next((a for a in annotations if a["sample_id"]==sha_primary_sample[digest]),None)
                    if prior and prior["canonical_label"]==label:dup_id=prior["sample_id"]
                annotations.append({"sample_id":sid,"source_dataset":"WLASL_medical_candidates","source_split":x.get("split",""),"canonical_label":label,"source_label":c["gloss"],"signer_id":x.get("signer_id",""),"source_video_id":vid,"source_video_key":key,"source_url":url,"frame_start":x.get("frame_start",""),"frame_end":x.get("frame_end",""),"source_fps":x.get("fps",""),"bbox_json":json.dumps(x.get("bbox",[]),separators=(",",":")),"asset_id":aid,"media_status":"present_exact_duplicate" if dup_id else "present","quality_status":"decoded_first_frame","sha256":digest,"duplicate_of_sample_id":dup_id,"training_note":"Exact duplicate of a local project sample; keep one copy for training." if dup_id else ""})
                if dup_id:
                    audit.append({"source_dataset":"WLASL","source_ref":vid,"status":"exact_duplicate_file","detail":"same SHA-256 as "+dup_id})
            else:
                annotations.append({"sample_id":sid,"source_dataset":"WLASL_medical_candidates","source_split":x.get("split",""),"canonical_label":label,"source_label":c["gloss"],"signer_id":x.get("signer_id",""),"source_video_id":vid,"source_video_key":key,"source_url":url,"frame_start":x.get("frame_start",""),"frame_end":x.get("frame_end",""),"source_fps":x.get("fps",""),"bbox_json":json.dumps(x.get("bbox",[]),separators=(",",":")),"media_status":status,"quality_status":"not_available_locally","training_note":"Retrieve source video under its applicable terms before training."})
    for r in project_meta:
        if r.get("duplicate_of"):audit.append({"source_dataset":"akasheroor_asl","source_ref":r["video_id"],"status":"exact_duplicate_file","detail":"same SHA-256 as "+r["duplicate_of"]})
        if r.get("decode_status")=="frame_count_mismatch":audit.append({"source_dataset":"akasheroor_asl","source_ref":r["video_id"],"status":"frame_count_mismatch","detail":"retained once; review before training"})
    for fp,(_,_,status) in wlasl_cache.items():
        if status!="present":audit.append({"source_dataset":"WLASL","source_ref":Path(fp).name,"status":status,"detail":"not copied to videos folder"})
    for a in assets:a["source_datasets"]="|".join(sorted(asset_sources[a["asset_id"]]));a["source_refs"]="|".join(sorted(set(asset_refs[a["asset_id"]])))
    write_csv(OUTPUT/"annotations"/"samples.csv",annotations,ANN_FIELDS);write_csv(OUTPUT/"annotations"/"assets.csv",assets,ASSET_FIELDS);write_csv(OUTPUT/"annotations"/"media_audit.csv",audit,["source_dataset","source_ref","status","detail"])
    shutil.copy2(MSASL/"C-UDA-0.1_annotated_discussion.pdf",OUTPUT/"licenses"/"MS-ASL-C-UDA-v0.1-draft.pdf");shutil.copy2(WLASL/"C-UDA-1.0.pdf",OUTPUT/"licenses"/"WLASL-C-UDA-1.0.pdf");shutil.copy2(Path(__file__),OUTPUT/"scripts"/"build_dataset_aya_asl.py")
    counts=Counter(a["canonical_label"] for a in annotations);sources=Counter(a["source_dataset"] for a in annotations);media=Counter(a["media_status"] for a in annotations)
    summary={"dataset_name":"dataset_Aya_ASL","scope":"medical ASL subset","annotation_rows":len(annotations),"unique_labels":len(counts),"unique_local_assets":len(assets),"annotations_by_source":dict(sources),"annotations_by_media_status":dict(media),"classes":dict(sorted(counts.items())),"warnings":["ASL_medical.zip overlaps the medical subset of MS-ASL; it is represented once, with DIZZY added from full MS-ASL.","Original source splits are retained; pooled training_split is blank pending a grouped split.","MS-ASL clips are external URL references and are not downloaded.","Unusable WLASL local error files are recorded in media_audit.csv."]}
    (OUTPUT/"dataset_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    readme=f'''# dataset_Aya_ASL

Unified medical ASL dataset assembled from the local project corpus, the ASL_medical subset of MS-ASL, and WLASL medical candidate annotations. This is a local research dataset.

## Contents

- {len(annotations)} annotation rows, {len(counts)} gloss labels, and {len(assets)} unique local video assets.
- Existing project corpus: 462 source rows; exact byte copies share one stored asset. Two frame-count discrepancies are retained and flagged.
- MS-ASL: the 15 classes from ASL_medical.zip are represented once, plus DIZZY rows from full MS-ASL. The package contains annotations and URLs, not video files, so these records have no local media.
- WLASL: 311 medical candidate annotations across 26 glosses. 102 candidate assets were locally readable (101 MP4 and one WebM video stream); 10 are byte-identical to existing local clips and share their stored asset. Unavailable or unreadable items remain in the manifest.
- ASL_medical.zip overlaps the 15-class MS-ASL medical subset and is not counted twice. Full non-medical vocabularies are omitted; this is the medical subset for the DL ASL project.

## Layout

- videos: one file per unique locally available video asset.
- annotations/samples.csv: unified annotation manifest. Original partitions are in source_split; training_split is blank until grouped partitions are assigned.
- annotations/assets.csv: asset paths, SHA-256 hashes, media dimensions and provenance.
- annotations/media_audit.csv: duplicates, frame-count discrepancies and unusable WLASL files.
- licenses: license documents packaged with MS-ASL and WLASL.
- dataset_summary.json: counts by source, label and media status.
- scripts/build_dataset_aya_asl.py: local build script.

## Training preparation

Do not split rows that share asset_id or source_video_key across train/validation/test. Pooling sources can leak the same video across splits, so assign new grouped partitions before training. HURT and PAIN are separate labels pending ASL-language validation. Labels inherited from file names or metadata have not all been checked by an ASL expert.

The included C-UDA documents limit the supplied data to computational use and specify attribution/downstream terms for redistribution. The MS-ASL PDF is labeled an annotated discussion draft. The datasets disclaim warranties and do not establish rights to every underlying video. Keep this local to the authorized research workflow unless terms are checked for the intended sharing.

## Sources

- MS-ASL: Vaezi Joze and Koller, BMVC 2019; Microsoft Research project: https://www.microsoft.com/en-us/research/project/ms-asl/.
- WLASL: Li et al., WACV 2020; repository: https://github.com/dxli94/WLASL.
- Existing clips: akasheroor/American-Sign-Language-Dataset, imported from the local project cache.
'''
    (OUTPUT/"README.md").write_text(readme,encoding="utf-8")
    print(json.dumps({"annotation_rows":len(annotations),"labels":len(counts),"assets":len(assets),"sources":dict(sources),"media_status":dict(media),"path":str(OUTPUT)},ensure_ascii=False,indent=2))
if __name__=="__main__":main()

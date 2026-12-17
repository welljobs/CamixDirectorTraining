"""Opt-in, content-pinned installation of local research weights; never uploads media."""
import argparse
import hashlib
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from camix_director.weights_v2 import ASSETS

DIRECT = {
    'yunet.onnx':'https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
    'light-asd.model':'https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/ed38c232de5efe0261dbd68627c0ade7cdfe14eb/weight/pretrain_AVA_CVPR.model',
    'ssdlite.pth':'https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth',
    'r3d.pth':'https://download.pytorch.org/models/r3d_18-b3b3357e.pth',
    'syncnet.model':'https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model',
}
HUB = {
    'text':'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42',
    'whisper':'Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356',
}


def source(name):
    if name in DIRECT:
        return DIRECT[name]
    group,filename=name.split('/')
    return f'https://huggingface.co/{HUB[group]}/{filename}'


def install(path,name,expected,download):
    folder='active-speaker' if name in ('yunet.onnx','light-asd.model') else 'assets'
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT/'data/perception_v2'/folder):
        raise ValueError('Invalid asset path: '+name)
    if path.exists():
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise ValueError('Existing file has unexpected digest; refusing replacement: '+name)
        return
    if not download:
        raise ValueError('Missing '+name+'; inspect source and license before using --download')
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temp:
        digest=hashlib.sha256()
        with urllib.request.urlopen(source(name),timeout=120) as response:
            if not response.geturl().startswith('https://'):
                raise ValueError('HTTPS required')
            while block:=response.read(1024*1024):
                if temp.tell()+len(block)>600*1024**2:
                    raise ValueError('Oversize asset: '+name)
                digest.update(block)
                temp.write(block)
        if digest.hexdigest()!=expected:
            raise ValueError('Asset digest mismatch: '+name)
        temp.flush()
        path.hardlink_to(temp.name)  # fails if another process already published a file


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true',help='Fetch missing weights after reviewing their terms')
    parser.add_argument('--list',action='store_true',help='Print pinned URLs and SHA-256 only')
    optional=parser.add_mutually_exclusive_group()
    optional.add_argument('--scene-guard',action='store_true',help='Only the people and face detectors for scene safety')
    optional.add_argument('--shared-mix',action='store_true',help='Only YuNet and Light-ASD for local shared audio')
    args=parser.parse_args()
    assets,folder=ASSETS,'assets'
    if args.shared_mix:
        from camix_director.shared_asd_v2 import ASSETS as assets
        folder='active-speaker'
    if args.scene_guard:
        from camix_director.scene_probe_v2 import ASSETS as scene_assets
        assets={Path(name).name:h for name,h in scene_assets.items()}
    for name,expected in assets.items():
        if args.scene_guard:
            folder='active-speaker' if name=='yunet.onnx' else 'assets'
        if args.list:
            print(name,expected,source(name))
        else:
            install(ROOT/'data/perception_v2'/folder/name,name,expected,args.download)
            print('verified',name,flush=True)

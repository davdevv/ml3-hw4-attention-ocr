from pathlib import Path
import argparse, os, subprocess, sys, shutil

parser=argparse.ArgumentParser()
parser.add_argument('dataset_root',type=Path)
parser.add_argument('--workspace',type=Path,default=Path('reproduced-study'))
args=parser.parse_args()
source=args.dataset_root.resolve()
workspace=args.workspace.resolve()
workspace.mkdir(parents=True,exist_ok=True)
(workspace/'work').mkdir(exist_ok=True)
env=os.environ.copy()
env.update({'DATASET_ROOT':str(source),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLCONFIGDIR':str(workspace/'work/matplotlib')})
code=Path(__file__).resolve().parent
for name in ['extract_features.py','find_near_duplicates.py','analyze_eda.py','validate_domain.py','plot_eda.py','build_eda_report.py']:
    subprocess.run([sys.executable,'-u',str(code/name)],cwd=workspace,env=env,check=True)
destination=workspace/'outputs/eda'
shutil.copytree(code,destination/'code',dirs_exist_ok=True)
shutil.copy2(code.parent/'README.txt',destination/'README.txt')
shutil.make_archive(str(workspace/'outputs/plate_data_research'),'zip',root_dir=workspace/'outputs',base_dir='eda')
print(destination/'report.html')

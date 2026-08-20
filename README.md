### 環境
```bash
git clone https://github.com/tso0216/test.git
cd test

python -m venv .venv
source .venv/bin/activate      
pip install -r requirements.txt
```


### run

```bash
cd v2_ddae_base
python optuna_search.py --epoch 3000 --trial 150
```



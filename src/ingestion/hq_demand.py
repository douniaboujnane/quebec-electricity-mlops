import yaml

def load_config(file_path):
  with open(file=file_path, encoding="utf-8") as f:
    config = yaml.safe_load(f)
  return config

def build_url_config(config):
  cfg = config['ingestion']
  base_url = cfg['base_url']
  dataset_id = cfg['dataset_id']
  dataset_format = cfg['dataset_format']
  return f"{base_url}/{dataset_id}/exports/{dataset_format}"
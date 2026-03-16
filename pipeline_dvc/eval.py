import pandas as pd
import joblib
from omegaconf import OmegaConf
from sklearn.metrics import accuracy_score,f1_score

def evaluate(config):
    print("[INFO] evaluating model...")

    test_input = joblib.load(config.features.test_feats_save_path)
    test_df = pd.read_csv(config.data.test_csv_save_path)
    
    test_output = test_df['label'].values

    # loading model
    model = joblib.load(config.train.model_save_path)

    # metrics
    metric_name = config.evaluate.metric

    metric_map = {
        "accuracy" : accuracy_score,
        "f1" : f1_score
    }[metric_name]

    # predictions
    predicted_test_output = model.predict(test_input)

    result = metric_map(test_output,predicted_test_output)
    result_dict = {metric_name : float(result)}

    OmegaConf.save(result_dict,config.evaluate.results_save_path)

if __name__=="__main__":
    config = OmegaConf.load("./params.yaml")
    evaluate(config)
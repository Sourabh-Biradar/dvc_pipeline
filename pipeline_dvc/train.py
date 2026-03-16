import pandas as pd
import joblib
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression


def train(config):
    print("[INFO] training...")

    trian_input = joblib.load(config.features.train_feats_save_path)
    train_output = pd.read_csv(config.data.train_csv_save_path)['label'].values

    # loading params
    penalty = config.train.penalty
    C = config.train.C
    solver = config.train.solver

    # training model
    model = LogisticRegression(penalty=penalty,C=C,solver=solver)
    model.fit(trian_input,train_output)

    # saving model
    joblib.dump(model,config.train.model_save_path)




if __name__ == "__main__":
    config = OmegaConf.load("./params.yaml")
    train(config)
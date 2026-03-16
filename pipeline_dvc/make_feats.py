import pandas as pd
import joblib
from omegaconf import OmegaConf
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer

def make_feats(config):
    print('[INFO] preparing feats...')

    train_df = pd.read_csv(config.data.train_csv_save_path)
    test_df = pd.read_csv(config.data.test_csv_save_path)

    vectorizer_name = config.features.vectorizer
    vectorizer_map = {
        "count-vectorizer" : CountVectorizer,
        "tfidf_vectorizer" : TfidfVectorizer
    }
    vectorizer = vectorizer_map[vectorizer_name](stop_words='english')

    train_input = vectorizer.fit_transform(train_df['review'])
    test_input = vectorizer.transform(test_df['review'])

    # saving as .joblib
    joblib.dump(train_input,config.features.train_feats_save_path)
    joblib.dump(test_input,config.features.test_feats_save_path)

if __name__ == "__main__":
    config = OmegaConf.load("./params.yaml")

    make_feats(config)
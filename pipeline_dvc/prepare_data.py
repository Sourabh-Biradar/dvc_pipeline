from omegaconf import OmegaConf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def prepare_data(config):
    print('[INFO] preparing data...')

    df = pd.read_csv(config.data.csv_file_path)
    print(df.head())

    # convert sentiments to int
    le = LabelEncoder()
    df['label'] = le.fit_transform(df['sentiment'])
    
    # train-test split
    test_size = config.data.test_set_ratio
    random_state = config.data.random_state
    train_df,test_df = train_test_split(df,test_size=test_size,stratify=df['label'],random_state=random_state)

    # save as trian.csv & test.csv
    train_df.to_csv(config.data.train_csv_save_path,index=False)
    test_df.to_csv(config.data.test_csv_save_path,index=False)

if __name__ == "__main__":

    config = OmegaConf.load('./params.yaml')

    prepare_data(config)
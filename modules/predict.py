import os
import pandas as pd
import dill
import json
from glob import glob


def predict():
    path = os.environ.get('PROJECT_PATH', '.')

    model_files = glob(f'{path}/data/models/cars_pipe_*.pkl')
    model_path = model_files[0]
    with open(model_path, 'rb') as f:
        model = dill.load(f)

    test_files = glob(f'{path}/data/test/*.json')
    predictions = []
    for file in test_files:
        with open(file, 'r') as f:
            json_data = json.load(f)
            df_test = pd.DataFrame([json_data])
        y_pred = model.predict(df_test)
        pred_df = pd.DataFrame({
            'id': df_test['id'],
            'prediction': y_pred
        })
        predictions.append(pred_df)


    final_df = pd.concat(predictions, ignore_index=True)
    final_df.to_csv(f'{path}/data/predictions/predictions.csv', index=False)


if __name__ == "__main__":
    predict()
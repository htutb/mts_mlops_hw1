import pandas as pd
import logging
from catboost import CatBoostClassifier
import json 
import matplotlib.pyplot as plt
import shutil

# Настройка логгера
logger = logging.getLogger(__name__)

logger.info('Importing pretrained model...')

# Import model
model = CatBoostClassifier()
model.load_model("models/catboost.cbm")

# Define optimal threshold
model_th = 0.98
logger.info('Pretrained model imported successfully...')

# Make prediction
def make_pred(dt, path_to_file):

    preds = model.predict_proba(dt)[:, 1]

    # Make submission dataframe
    submission = pd.DataFrame({
        'index':  pd.read_csv(path_to_file).index,
        'prediction': (preds > model_th) * 1
    })
    logger.info('Prediction complete for file: %s', path_to_file)

    shutil.copy(
    "models/top5_feature_importances.json",
    "/app/output/top5_feature_importances.json" 
    )

    logger.info('Static Top5 feature importances copied to /app/output/')

    plt.figure(figsize=(6, 4))
    plt.hist(preds, bins=30, alpha=0.7)
    plt.title("Distribution of prediction scores")
    plt.xlabel("Prediction probability (class=1)")
    plt.ylabel("Count")

    plt.savefig("/app/output/prediction_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()

    logger.info('Prediction distribution plot saved to /app/output/prediction_distribution.png')

    # Return proba for positive class
    return submission

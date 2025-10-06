import numpy as np
from ucimlrepo import fetch_ucirepo 
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import MDS, TSNE
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed


datasets = {
    'predict_students_dropout_and_academic_success': 697,
    'contraceptive_method_choice': 30,
    'rice_cammeo_and_osmancik': 545
}

def process_dataset(name, dataset_id):
    # Fetches the dataset here instead of outside the function as it for some reason stopped working when I tried to do it outside.
    # Potential issue with python version as it works on one comupter but not the other. Works like this all the time however.
    dataset = fetch_ucirepo(id=dataset_id)
    X = dataset.data.features
    y = dataset.data.targets

    # Standardizes the features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Applies DR techniques.
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    mds = MDS(n_components=2, random_state=42, n_jobs=-1)
    X_mds = mds.fit_transform(X_scaled)

    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=300)
    X_tsne = tsne.fit_transform(X_scaled)

    if isinstance(y, np.ndarray):
        y = pd.Series(y, name='label')

    data_frames = {
        'PCA': pd.DataFrame(X_pca),
        'MDS': pd.DataFrame(X_mds),
        't-SNE': pd.DataFrame(X_tsne)
    }

    for df in data_frames.values():
        df['label'] = y

    return name, data_frames

# Parallel processing of datasets, is supposed to make the runtime faster, unsure of how well it works however. Didn't bother to let it run for long without it so I'm keeping it.
results = Parallel(n_jobs=-1)(delayed(process_dataset)(name, dataset_id) for name, dataset_id in datasets.items())

fig, axs = plt.subplots(3, 3, figsize=(15, 15))

# Plot results
for i, (dataset_name, data_frames) in enumerate(results):
    for j, (method_name, df) in enumerate(data_frames.items()):
        ax = axs[i, j]
        # Usure whether writing scatterplot in instructions meant to use this or just use usual scatter. Using scatterplot here however.
        sns.scatterplot(ax=ax, data=df, x=df.columns[0], y=df.columns[1], hue='label', palette='viridis', s=50, edgecolor='k')
        ax.set_title(f"{dataset_name}: {method_name}")
        ax.set_xlabel('')
        ax.set_ylabel('')
        

plt.tight_layout()
plt.show()

# For the data set called "predict_students_dropout_and_academic_success" the t-SNE method seems to have the best separation of the classes, as in the other technique
# there are more or less just one big cluster. The classes seem decently seperated with "dropout" especially being mostly seperated from the rest.
# Graduate and enrolled seem to overlap quite a bit and becomes very clear in PCA and MDS.
# For the data set called "contraceptive_method_choice" the classes are not very well seperated in any of the techniques, but t-SNE if any seems to have the best separation.
# The classes are very much overlapping in all techniques, and looks close to randomized, but with t-SNE as mentioned there are some sort of seperation at least.
# For the data set called "rice_cammeo_and_osmancik" the classes are quite well seperated in all techniques, and I would say that all techniques are more or less equally good at separating the classes.
# In PCA and MDS the classes are clearly seperated in the middle of a large cluster, while in t-SNE the classes have been split up in a "brain looking" shape with some blankspace in between smaller clusters,
# but the two classes are still clearly seperated.

# Some issue with how slow the program runs, unsure why though. Saving the printed plots as images.
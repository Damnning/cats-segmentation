import os

from sentence_transformers import SentenceTransformer
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.cluster import KMeans
import json
from scipy.spatial.distance import cdist

# В этом файле отбираются наиболее различающиеся фотографии котов


def cluster_cats() -> None:
    """
    Функция для кластеризации датасета с котами
    :return: None
    """
    model = SentenceTransformer('clip-ViT-B-32')

    # В raw_data/cats должен находиться датасет с котами, я использовал:
    # https://github.com/GurSergey/datathon_comanda_AA.git
    base_path = Path('../../raw_dat/cats')
    image_files = [p for p in base_path.rglob('*.jpg')]

    embeddings = {}
    for image_path in tqdm(image_files):
        try:
            image = Image.open(image_path)
            embeddings[str(image_path)] = model.encode(image)
        except Exception as e:
            print(e)

    savable_embeddings = {k: v.tolist() for k, v in embeddings.items()}

    with open('../../raw_data/embeddings.json', 'w') as f:
        json.dump(savable_embeddings, f)


def generate_cat_clusters_report() -> None:
    """
    Функция для генерации markdown отчёта о кластеризации фотографий
    :return: None
    """
    with open('data/embeddings.json') as f:
        embeddings = json.load(f)

    embeddings_list = np.array([v for v in embeddings.values()])

    n_clusters = int(len(embeddings_list) / 50)
    k_means = KMeans(n_clusters=n_clusters, random_state=42)

    k_means.fit(embeddings_list)

    centers = k_means.cluster_centers_

    filenames = list(embeddings.keys())

    distances = cdist(centers, embeddings_list, metric='euclidean')

    sorted_indices = np.argsort(distances, axis=1)
    os.mkdir('../../results', exist_ok=True)
    for i, cluster in enumerate(sorted_indices):
        md = ''
        md += f'# cluster {i} \n'
        for idx in cluster:
            clean_path = filenames[idx].replace("\\", "/")
            md += f"![[{clean_path}]]\n"
        with open(f'../../results/cluster{i}.md', 'w', encoding='utf-8') as f:
            f.write(md)


def main():
    cluster_cats()
    generate_cat_clusters_report()


if __name__ == "__main__":
    main()

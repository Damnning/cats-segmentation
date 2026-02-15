import os
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class Augmentation:
    img: np.ndarray
    polygon: np.ndarray
    class_id: int
    filename: str


class DataProcessor():
    def __init__(self, dataset_dir: str) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.augmentations_dir = Path(os.path.join(self.dataset_dir, 'images/augmentations'))
        self.dataset_data_path = Path(os.path.join(self.dataset_dir, 'data.yaml'))
        self.train_data_path = Path(os.path.join(self.dataset_dir, 'train.txt'))
        self.train_dir = Path(os.path.join(self.dataset_dir, 'images/train'))
        self.train_labels_dir = Path(os.path.join(self.dataset_dir, 'labels/train'))
        self.val_data_path = Path(os.path.join(self.dataset_dir, 'val.txt'))
        self.val_dir = Path(os.path.join(self.dataset_dir, 'images/val'))

    def _get_directory_files(self, path: Path) -> str:
        data = ''
        for file in path.iterdir():
            if file.is_file():
                data += file.resolve().as_posix() + '\n'

        return data

    def update_dataset_data(self) -> None:
        train_data = (self._get_directory_files(self.train_dir)
                      + self._get_directory_files(self.augmentations_dir))

        val_data = self._get_directory_files(self.val_dir)

        with open(self.train_data_path, 'w', encoding='utf-8') as file:
            file.write(train_data)

        with open(self.val_data_path, 'w', encoding='utf-8') as file:
            file.write(val_data)

    def _load_tails(self):
        """
        Загружает и обрезает маски хвостов из трейна
        :return: Список списков: 1 - вырезанное изображение, 2 - class id
        """
        tails = []
        for img_path in self.train_dir.glob('*.jpg'):
            img = self.imread_unicode(str(img_path))
            h, w = img.shape[:2]
            label_path = self.train_labels_dir / f'{img_path.stem}.txt'
            with open(label_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            for line_idx, line in enumerate(lines):
                parts = line.strip().split()

                if len(parts) < 7:
                    continue

                class_id = int(parts[0])
                polygon = list(map(float, parts[1:]))

                points = []
                for i in range(0, len(polygon), 2):
                    x = int(polygon[i] * w)
                    y = int(polygon[i + 1] * h)
                    x = max(0, min(w - 1, x))
                    y = max(0, min(h - 1, y))
                    points.append([x, y])

                mask = np.zeros((h, w), dtype=np.uint8)
                points = np.array(points, dtype=np.int32)
                cv2.fillPoly(mask, [points], 255)
                x, y, b2, bh = cv2.boundingRect(points)
                tail_crop = img[y: y + bh, x: x + b2].copy()
                mask_crop = mask[y: y + bh, x: x + b2].copy()

                rgba = cv2.cvtColor(tail_crop, cv2.COLOR_BGR2BGRA)
                rgba[:, :, 3] = mask_crop

                points_local = points.copy()
                points_local[:, 0] -= x
                points_local[:, 1] -= y

                tails.append([rgba, points_local, class_id])
        return tails

    def imread_unicode(self, path: str) -> np.ndarray:
        """
        Читает изображение с поддержкой Unicode (кириллицы) в пути
        :param path: Путь к изображению
        :return: Прочитанное изображение
        """
        with open(path, 'rb') as f:
            data = f.read()

        # Декодируем изображение из байтов
        img_array = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        return img

    def clear_augmentations(self) -> None:
        """
        Очистка ранее сгенерированных аугментаций
        :return: None
        """
        if not self.augmentations_dir.exists():
            return

        for path in self.augmentations_dir.iterdir():
            if path.is_file():
                filename = path.stem
                path.unlink()

                label_path = self.train_labels_dir / f'{filename}.txt'
                if label_path.exists():
                    label_path.unlink()

        self.update_dataset_data()

    def _paste_tail_to_background(self, img: np.ndarray, background: np.ndarray, points: np.ndarray) -> Tuple[
        np.ndarray, np.ndarray]:
        """
        Объединяет сегмент изображения с фоном
        :param img: Изображение (BGRA в альфа канале маска)
        :param background: Фоновое изображенние
        :return:
        """
        bg = background.copy()
        h, w, _ = bg.shape
        ih, iw, _ = img.shape
        scale = random.uniform(0.5, 1.2)
        new_w = int(iw * scale)
        new_h = int(ih * scale)
        if new_w >= w:
            scale = (w - 10) / iw
            new_w = int(iw * scale)
            new_h = int(ih * scale)
        if new_h >= h:
            scale = min(scale, (h - 10) / ih)
            new_w = int(iw * scale)
            new_h = int(ih * scale)

        img_resized = cv2.resize(img, (int(iw * scale), int(ih * scale)))
        ih, iw = img_resized.shape[:2]

        x = random.randint(0, w - iw)
        y = random.randint(0, h - ih)

        overlay_img = img_resized[:, :, :3]
        mask = img_resized[:, :, 3] / 255.0
        mask = np.expand_dims(mask, axis=-1)

        roi = bg[y: y + ih, x: x + iw]
        blended = (overlay_img * mask + roi * (1 - mask)).astype(np.uint8)

        bg[y: y + ih, x: x + iw] = blended

        new_points = points.astype(float)
        new_points *= scale
        new_points[:, 0] += x
        new_points[:, 1] += y
        new_points = new_points.astype(np.int32)

        return bg, new_points

    def _save_to_disk(self, augmentations: List[Augmentation]) -> None:
        """
        Сохраняет аугментации в датасет
        :param augmentations: Список аугментированных объектов
        :return: None
        """
        self.augmentations_dir.mkdir(parents=True, exist_ok=True)
        for augmentation in augmentations:
            path = str(self.augmentations_dir.resolve() / f'{augmentation.filename}.jpg')
            cv2.imwrite(path, augmentation.img)

            h, w = augmentation.img.shape[:2]
            normalized = augmentation.polygon.copy().astype(float)
            normalized[:, 0] /= w
            normalized[:, 1] /= h
            label = f'{augmentation.class_id} {" ".join(str(x) for x in normalized.ravel())}'
            with open(self.train_labels_dir / f'{augmentation.filename}.txt', 'w') as label_file:
                label_file.write(label)
        self.update_dataset_data()

    def add_background_augmentations(self, backgrounds_dir: str, num_samples: int = 50) -> None:
        """
        Сгенерировать аугментации хвостов на различных фонах
        :param backgrounds_dir: Папка с фонами (.jpg .jpeg .png)
        :param num_samples: Число аугментаций которое требуется получить
        :return: None
        """
        self.clear_augmentations()
        backgrounds = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            backgrounds.extend(Path(backgrounds_dir).glob(ext))
        tails = self._load_tails()
        augmentations = []
        for i in range(num_samples):
            bg = self.imread_unicode(str(random.choice(backgrounds)))
            bg = cv2.resize(bg, (640, 640))

            # num_tails = random.randint(1, 3)

            # for _ in range(num_tails):
            tail, points, class_id = random.choice(tails)
            blended, new_points = self._paste_tail_to_background(tail, bg, points.copy())
            augmentations.append(Augmentation(img=blended,
                                              polygon=new_points,
                                              class_id=class_id,
                                              filename=f'augmentation_tail_{i}'))
        self._save_to_disk(augmentations)


processor = DataProcessor('../../data')
# processor.update_dataset_data()
# processor.clear_augmentations()
processor.add_background_augmentations('../../data/backgrounds', 30)

import os
from pathlib import Path

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import cv2
from ultralytics import YOLO
from PIL import Image
import numpy as np
from datetime import datetime
from src.predict.predict import predict

app = Flask(__name__)

# Конфигурация
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB максимальный размер файла
curr_path = Path(__file__).parent.resolve()
print(curr_path)
app.config['UPLOAD_FOLDER'] = (curr_path / 'static/uploads').as_posix()
app.config['RESULTS_FOLDER'] = (curr_path / 'static/results').as_posix()

# Разрешенные расширения файлов
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
ALLOWED_EXTENSIONS = ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS

# Создаем необходимые папки
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)


# model = YOLO('../../models/best.pt')


def allowed_file(filename):
    """Проверка разрешенного расширения файла"""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def is_image(filename):
    """Проверка, является ли файл изображением"""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS


def is_video(filename):
    """Проверка, является ли файл видео"""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS


def process_image(image_path, output_path):
    """Обработка изображения с помощью YOLO"""
    try:
        # Выполняем сегментацию
        results = predict(image_path=image_path)

        # Сохраняем результат
        for r in results:
            im_array = r.plot()  # Рисуем маски и боксы
            im = Image.fromarray(im_array[..., ::-1])  # RGB to BGR
            im.save(output_path)

        return True, "Изображение успешно обработано"
    except Exception as e:
        return False, f"Ошибка при обработке изображения: {str(e)}"


def process_video(video_path, output_path):
    """Обработка видео с помощью YOLO"""
    try:
        cap = cv2.VideoCapture(video_path)

        # Получаем параметры видео
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Настраиваем writer для записи видео
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            print(f"Обработка кадра {frame_count}/{total_frames}")

            # Выполняем сегментацию на кадре
            results = predict(image_path=frame)

            # Рисуем результаты на кадре
            for r in results:
                annotated_frame = r.plot()
                out.write(annotated_frame)

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        return True, "Видео успешно обработано"
    except Exception as e:
        return False, f"Ошибка при обработке видео: {str(e)}"


@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Обработка загруженного файла"""
    if 'file' not in request.files:
        return jsonify({'error': 'Файл не найден'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'Файл не выбран'}), 400

    if file and allowed_file(file.filename):
        # Сохраняем загруженный файл
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = secure_filename(file.filename)
        name, ext = os.path.splitext(filename)
        filename = f"{name}_{timestamp}{ext}"

        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)

        # Определяем путь для результата
        output_filename = f"result_{filename}"
        output_path = os.path.join(app.config['RESULTS_FOLDER'], output_filename)

        # Обрабатываем файл
        if is_image(filename):
            success, message = process_image(input_path, output_path)
            file_type = 'image'
        elif is_video(filename):
            # Для видео меняем расширение на mp4
            output_path = os.path.splitext(output_path)[0] + '.mp4'
            output_filename = os.path.basename(output_path)
            success, message = process_video(input_path, output_path)
            file_type = 'video'
        else:
            return jsonify({'error': 'Неподдерживаемый тип файла'}), 400

        if success:
            return jsonify({
                'success': True,
                'message': message,
                'input_file': f'/static/uploads/{filename}',
                'output_file': f'/static/results/{output_filename}',
                'file_type': file_type
            })
        else:
            return jsonify({'error': message}), 500

    return jsonify({'error': 'Неверный формат файла'}), 400


@app.route('/static/<path:filename>')
def static_files(filename):
    """Обслуживание статических файлов"""
    return send_from_directory('static', filename)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
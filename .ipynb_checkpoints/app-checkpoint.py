from flask import Flask, render_template, request, send_file
import os
from main import process_video

app = Flask(__name__)

UPLOAD_FOLDER = 'static'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['video']
        if file:
            input_path = os.path.join(UPLOAD_FOLDER, 'input.mp4')
            output_path = os.path.join(UPLOAD_FOLDER, 'output.mp4')
            file.save(input_path)

            # Call your OpenCV function
            process_video(input_path, output_path)

            return render_template('index.html', processed=True, video_path=output_path)
    return render_template('index.html', processed=False)

if __name__ == '__main__':
    app.run(debug=True)

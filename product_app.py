"""Run the classical product picker in Chrome using a local Python server."""

import argparse
import base64
import binascii
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from detect import detect, write_results


PROJECT = Path(__file__).resolve().parent
MAX_BODY_BYTES = 12 * 1024 * 1024
MAX_SIDE = 2048

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Classical Product Vision</title>
<style>
  :root { color-scheme: light; font: 16px system-ui, sans-serif; color: #21372f; background: #f2f5ef; }
  body { max-width: 1050px; margin: 28px auto; padding: 0 18px 24px; }
  h1 { margin: 0 0 6px; font-size: 1.7rem; }
  h2 { font-size: 1.22rem; }
  p { margin: 8px 0 16px; }
  .controls { display: flex; align-items: end; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  label { display: grid; gap: 4px; }
  input, button { font: inherit; border: 1px solid #98ab9e; border-radius: 6px; padding: 8px; }
  input, button { background: #fff; color: inherit; max-width: 100%; box-sizing: border-box; }
  button { cursor: pointer; }
  button:disabled { opacity: .45; cursor: default; }
  #run { background: #1c6046; color: white; border-color: #1c6046; }
  canvas, #annotated { max-width: 100%; height: auto; display: block; }
  canvas { cursor: crosshair; }
  [hidden] { display: none !important; }
  #samples { list-style: none; padding: 0; display: flex; gap: 6px; flex-wrap: wrap; }
  #samples li { display: flex; align-items: center; gap: 6px; padding: 4px 8px; background: #fff; border: 1px solid #98ab9e; border-radius: 6px; }
  .swatch { width: 14px; height: 14px; border-radius: 50%; border: 1px solid #577063; }
  details { margin-top: 10px; }
</style>
</head>
<body>
<h1>Find products by colour</h1>
<p>Open a photo, name a product, and click a visible part of it. Change the name to add another product.</p>
<div class="controls">
  <label>Photo <input id="photo" type="file" accept="image/*"></label>
  <label>Product name <input id="label" type="text" maxlength="60" placeholder="Blue bottle" autocomplete="off"></label>
  <button id="undo" type="button" disabled>Undo point</button>
  <button id="run" type="button" disabled>Run detection</button>
</div>
<canvas id="preview" hidden aria-label="Photo for picking product colours"></canvas>
<ul id="samples" aria-label="Picked colours"></ul>
<details>
  <summary>Detection settings</summary>
  <div class="controls">
    <label>Minimum saturation <input id="saturation" type="number" min="0" max="255" step="1" value="65"></label>
    <label>Minimum item area (%) <input id="area" type="number" min="0.01" max="99" step="0.01" value="0.20"></label>
  </div>
  <p>Raise saturation to ignore dull surfaces, or increase the minimum area to ignore small specks.</p>
</details>
<p id="status" role="status">Choose a JPG or PNG to start.</p>
<section id="result" hidden>
  <h2>Detection result</h2>
  <p id="counts"></p>
  <img id="annotated" alt="Photo annotated with detected items">
  <p><a id="image-download" download="annotated.jpg">Download annotated photo</a> · <a id="csv-download" download="detections.csv">Download detections CSV</a></p>
</section>
<script>
  const get = id => document.getElementById(id);
  const photo = get('photo');
  const name = get('label');
  const canvas = get('preview');
  const context = canvas.getContext('2d');
  const clean = document.createElement('canvas');
  const cleanContext = clean.getContext('2d');
  const status = get('status');
  const samples = [];
  let ready = false;
  let busy = false;
  let generation = 0;

  function refresh() {
    get('preview').hidden = !ready;
    get('undo').disabled = busy || !samples.length;
    get('run').disabled = busy || !ready || !samples.length;
    photo.disabled = busy;
    if (ready) context.drawImage(clean, 0, 0);
    const list = get('samples');
    list.replaceChildren();
    for (const [label, x, y, colour] of samples) {
      const item = document.createElement('li');
      const swatch = document.createElement('span');
      swatch.className = 'swatch';
      swatch.style.backgroundColor = colour;
      item.append(swatch, label);
      list.append(item);
      context.beginPath();
      context.arc(x, y, Math.max(5, canvas.width / 185), 0, Math.PI * 2);
      context.fillStyle = '#19382d';
      context.strokeStyle = '#fff';
      context.lineWidth = 2;
      context.fill();
      context.stroke();
    }
  }

  photo.onchange = () => {
    const file = photo.files[0];
    if (!file) return;
    const id = ++generation;
    ready = false;
    samples.length = 0;
    get('result').hidden = true;
    refresh();
    const url = URL.createObjectURL(file);
    const next = new Image();
    next.onload = () => {
      URL.revokeObjectURL(url);
      if (id !== generation) return;
      const scale = Math.min(1, 2048 / Math.max(next.naturalWidth, next.naturalHeight));
      canvas.width = clean.width = Math.max(1, Math.round(next.naturalWidth * scale));
      canvas.height = clean.height = Math.max(1, Math.round(next.naturalHeight * scale));
      cleanContext.drawImage(next, 0, 0, clean.width, clean.height);
      ready = true;
      status.textContent = 'Enter a product name, then click a visible part of it.';
      refresh();
    };
    next.onerror = () => {
      URL.revokeObjectURL(url);
      if (id === generation) status.textContent = 'Could not open that photo. Try a JPG or PNG.';
    };
    next.src = url;
  };

  canvas.onclick = event => {
    if (!ready || busy) return;
    const label = name.value.trim();
    if (!label) {
      status.textContent = 'Enter a product name before clicking the photo.';
      name.focus();
      return;
    }
    if (samples.length >= 32) {
      status.textContent = 'Use up to 32 sample points.';
      return;
    }
    const bounds = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(canvas.width - 1, Math.floor((event.clientX - bounds.left) * canvas.width / bounds.width)));
    const y = Math.max(0, Math.min(canvas.height - 1, Math.floor((event.clientY - bounds.top) * canvas.height / bounds.height)));
    const [r, g, b] = cleanContext.getImageData(x, y, 1, 1).data;
    samples.push([label, x, y, `rgb(${r}, ${g}, ${b})`]);
    get('result').hidden = true;
    status.textContent = 'Sample added. Pick another part, change the product name, or run detection.';
    refresh();
  };

  get('undo').onclick = () => {
    samples.pop();
    get('result').hidden = true;
    refresh();
  };

  get('run').onclick = async () => {
    const saturation = get('saturation');
    const area = get('area');
    if (!saturation.reportValidity() || !area.reportValidity()) return;
    busy = true;
    get('result').hidden = true;
    status.textContent = 'Detecting products…';
    refresh();
    try {
      const response = await fetch('/detect', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          image: clean.toDataURL('image/jpeg', .94).split(',')[1],
          samples: samples.map(([label, x, y]) => [label, x, y]),
          saturation: Number(saturation.value),
          min_area: Number(area.value) / 100
        })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Detection failed');
      get('annotated').src = get('image-download').href = 'data:image/jpeg;base64,' + data.image;
      get('csv-download').href = 'data:text/csv;base64,' + data.csv;
      get('counts').textContent = data.counts.length
        ? data.counts.map(([label, count]) => `${label}: ${count}`).join(' · ')
        : 'No matching items found.';
      get('result').hidden = false;
      status.textContent = 'Saved in ' + data.folder;
    } catch (error) {
      status.textContent = error.message;
    } finally {
      busy = false;
      refresh();
    }
  };
</script>
</body>
</html>
"""


def run_detection(payload):
    data = base64.b64decode(payload['image'], validate=True)
    # The browser sends a bounded JPEG so the clicks map to this exact image.
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or max(image.shape[:2]) > MAX_SIDE:
        raise ValueError('Use a valid image no larger than 2048 pixels per side')

    saturation = payload.get('saturation', 65)
    area = payload.get('min_area', .002)
    if type(saturation) is not int or not 0 <= saturation <= 255:
        raise ValueError('Minimum saturation must be an integer from 0 to 255')
    if type(area) not in (float, int) or not 0 < area < 1:
        raise ValueError('Minimum item area must be between 0 and 100 percent')

    points = payload['samples']
    if not isinstance(points, list) or not 1 <= len(points) <= 32:
        raise ValueError('Pick between 1 and 32 colour points')
    samples = []
    for point in points:
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError('Each sample needs a product name and a point in the photo')
        label, x, y = point
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 60:
            raise ValueError('Each product name must be between 1 and 60 characters')
        if type(x) is not int or type(y) is not int:
            raise ValueError('Sample coordinates must be whole numbers')
        samples.append((label.strip(), x, y))

    detections = detect(image, samples, min_area_fraction=area, min_saturation=saturation)
    parent = PROJECT / 'outputs' / 'browser'
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='run-', dir=parent))
    annotated = folder / 'annotated.jpg'
    csv_file = folder / 'detections.csv'
    write_results(image, detections, annotated, csv_file)
    return {
        'counts': sorted(Counter(label for label, _, _ in detections).items()),
        'image': base64.b64encode(annotated.read_bytes()).decode('ascii'),
        'csv': base64.b64encode(csv_file.read_bytes()).decode('ascii'),
        'folder': folder.relative_to(PROJECT).as_posix(),
    }


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status, payload):
        self.reply(status, json.dumps(payload).encode('utf-8'), 'application/json')

    def do_GET(self):
        if self.path != '/':
            self.send_error(404)
            return
        self.reply(200, PAGE.encode('utf-8'), 'text/html; charset=utf-8')

    def do_POST(self):
        if self.path != '/detect':
            self.send_error(404)
            return
        if self.headers.get_content_type() != 'application/json':
            self.reply_json(415, {'error': 'Expected a photo and sample points from the app'})
            return
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= MAX_BODY_BYTES:
                self.reply_json(413, {'error': 'Photo request is empty or too large'})
                return
            result = run_detection(json.loads(self.rfile.read(size)))
        except (KeyError, ValueError, TypeError, binascii.Error, cv2.error) as error:
            self.reply_json(400, {'error': str(error)})
            return
        except OSError as error:
            self.log_error('Could not save results: %s', error)
            self.reply_json(500, {'error': 'Could not save the detection results'})
            return
        self.reply_json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766, help='Browser port, or 0 for an available port')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'Open http://127.0.0.1:{server.server_port} in Chrome.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()

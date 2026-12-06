// WebSocket link to the local Python server. Decodes one binary packet per camera
// frame (see src/protocol.py) and reconnects forever if the server restarts.

const LANDMARK_SCALE = 4;
const decoder = new TextDecoder("utf-8");

export function decodePacket(buffer) {
  const view = new DataView(buffer);
  const headerLength = view.getUint32(0, true);
  let offset = 4;
  const header = JSON.parse(decoder.decode(new Uint8Array(buffer, offset, headerLength)));
  offset += headerLength;
  const landmarkLength = view.getUint32(offset, true);
  offset += 4;
  const raw = new Int16Array(buffer.slice(offset, offset + landmarkLength));
  offset += landmarkLength;
  const jpeg = buffer.byteLength > offset ? new Uint8Array(buffer, offset) : null;

  let cursor = 0;
  for (const face of header.faces) {
    const n = face.n || 0;
    const pts = new Float32Array(n * 2);
    for (let i = 0; i < n * 2; i++) pts[i] = raw[cursor + i] / LANDMARK_SCALE;
    cursor += n * 2;
    face.points = pts;
  }
  return { header, jpeg };
}

export class Link {
  constructor(url, { onFrame, onMessage, onStatus } = {}) {
    this.url = url;
    this.onFrame = onFrame;
    this.onMessage = onMessage;
    this.onStatus = onStatus;
    this.ws = null;
    this.connected = false;
    this.lastPacketAt = 0;
    this.packets = 0;
    this._retry = 500;
    this._decoding = false;
    this._pending = null;
    this._current = null;
    this.connect();
  }

  connect() {
    let ws;
    try {
      ws = new WebSocket(this.url);
    } catch (err) {
      this._scheduleReconnect();
      return;
    }
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      this.connected = true;
      this._retry = 500;
      this.onStatus?.("open");
    };
    ws.onmessage = (event) => {
      if (typeof event.data === "string") {
        try { this.onMessage?.(JSON.parse(event.data)); } catch (_) { /* ignore */ }
        return;
      }
      this.lastPacketAt = performance.now();
      this.packets++;
      this._pending = event.data; // keep only the newest packet
      this._pump();
    };
    ws.onclose = () => {
      this.connected = false;
      this.onStatus?.("closed");
      this._scheduleReconnect();
    };
    ws.onerror = () => ws.close();
    this.ws = ws;
  }

  _scheduleReconnect() {
    setTimeout(() => this.connect(), this._retry);
    this._retry = Math.min(this._retry * 1.6, 5000);
  }

  async _pump() {
    if (this._decoding || !this._pending) return;
    this._decoding = true;
    const buffer = this._pending;
    this._pending = null;
    try {
      const { header, jpeg } = decodePacket(buffer);
      let bitmap = null;
      if (jpeg && jpeg.byteLength) {
        bitmap = await createImageBitmap(new Blob([jpeg], { type: "image/jpeg" }));
      }
      const frame = { header, faces: header.faces, bitmap, receivedAt: performance.now() };
      // Free the previous picture right away: the kiosk runs for days.
      if (this._current?.bitmap && this._current.bitmap !== bitmap) this._current.bitmap.close();
      this._current = frame;
      this.onFrame?.(frame);
    } catch (err) {
      console.error("packet decode failed", err);
    } finally {
      this._decoding = false;
      if (this._pending) this._pump();
    }
  }

  send(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj));
  }
}

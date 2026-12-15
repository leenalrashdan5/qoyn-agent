// Voice input: record in the browser, convert to 16 kHz mono WAV, send to /voice (Gemini transcribes,
// dialect kept), and put the text in the box so the person can read and edit it before sending.
(() => {
  const MAX_SECONDS = 110;
  const EN = document.documentElement.lang === 'en';
  const T = (ar, en) => EN ? en : ar;

  function wav(buffer) {
    const data = buffer.getChannelData(0), rate = buffer.sampleRate;
    const out = new DataView(new ArrayBuffer(44 + data.length * 2));
    const str = (o, s) => { for (let i = 0; i < s.length; i++) out.setUint8(o + i, s.charCodeAt(i)); };
    str(0, 'RIFF'); out.setUint32(4, 36 + data.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
    out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
    out.setUint32(24, rate, true); out.setUint32(28, rate * 2, true); out.setUint16(32, 2, true);
    out.setUint16(34, 16, true); str(36, 'data'); out.setUint32(40, data.length * 2, true);
    for (let i = 0; i < data.length; i++) {
      const v = Math.max(-1, Math.min(1, data[i]));
      out.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    }
    return new Blob([out], { type: 'audio/wav' });
  }

  async function toWav(blob) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    try {
      const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
      const off = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
      const src = off.createBufferSource(); src.buffer = decoded; src.connect(off.destination); src.start();
      return wav(await off.startRendering());
    } finally { ctx.close && ctx.close(); }
  }

  function setup(btn) {
    const ta = document.getElementById(btn.dataset.target);
    const status = document.getElementById(btn.dataset.status);
    let rec = null, chunks = [], timer = null, t0 = 0, stream = null;
    const say = (html, cls) => { status.innerHTML = html; status.className = 'voice-status ' + (cls || ''); };
    const mmss = s => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;

    async function start() {
      if (!navigator.mediaDevices || !window.MediaRecorder) {
        say(T('المتصفح لا يدعم التسجيل الصوتي. اكتب النص بدل ذلك.', 'This browser cannot record audio. Please type instead.'), 'err'); return;
      }
      try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
      catch (e) { say(T('لم يُسمح باستخدام الميكروفون. اسمح به من إعدادات المتصفح، أو اكتب النص.', 'Microphone access was blocked. Allow it in the browser settings, or type instead.'), 'err'); return; }
      const type = ['audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg'].find(t => MediaRecorder.isTypeSupported(t)) || '';
      rec = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
      chunks = [];
      rec.ondataavailable = e => e.data.size && chunks.push(e.data);
      rec.onstop = send;
      rec.start();
      t0 = Date.now();
      document.body.classList.add('listening');
      btn.classList.add('on'); btn.setAttribute('aria-pressed', 'true');
      const tick = () => {
        const s = Math.floor((Date.now() - t0) / 1000);
        say(`<span class="dot"></span> ${T('أسمعك…', 'Listening…')} ${mmss(s)} · ${T('اضغط الميكروفون عندما تنتهي', 'tap the mic when you are done')}`, 'live');
        if (s >= MAX_SECONDS) stop();
      };
      tick(); timer = setInterval(tick, 500);
    }

    function stop() {
      clearInterval(timer);
      btn.classList.remove('on'); btn.setAttribute('aria-pressed', 'false');
      document.body.classList.remove('listening');
      if (rec && rec.state !== 'inactive') rec.stop();
      stream && stream.getTracks().forEach(t => t.stop());
    }

    async function send() {
      const raw = new Blob(chunks, { type: (rec && rec.mimeType) || 'audio/webm' });
      btn.disabled = true;
      document.body.classList.add('thinking');
      say('<span class="spinner"></span> ' + T('يحوّل Gemini صوتك إلى نص…', 'Gemini is turning your voice into text…'), 'busy');
      let body = new FormData(), file;
      try { file = await toWav(raw); } catch (e) { file = raw; }
      body.append('audio', file, file.type === 'audio/wav' ? 'voice.wav' : 'voice');
      try {
        const r = await fetch('/voice', { method: 'POST', body });
        const j = await r.json().catch(() => ({}));
        if (!r.ok || !j.text) throw new Error(j.error || T('تعذّر تحويل الصوت. حاول مرة أخرى.', 'Could not transcribe. Please try again.'));
        ta.value = ta.value.trim() ? ta.value.trim() + '\n' + j.text : j.text;
        ta.dispatchEvent(new Event('input'));
        ta.focus();
        say(T('✓ هذا ما سمعناه. راجعه وعدّله إن لزم، ثم أرسل.', '✓ Here is what we heard. Review it, edit if needed, then send.'), 'ok');
      } catch (e) {
        say(e.message, 'err');
      } finally {
        btn.disabled = false;
        document.body.classList.remove('thinking');
      }
    }

    btn.addEventListener('click', () => (rec && rec.state === 'recording') ? stop() : start());
  }

  document.querySelectorAll('[data-voice]').forEach(setup);
})();

const base = process.env.REACT_APP_API_URL ??
  (process.env.NODE_ENV === 'development' ? 'http://127.0.0.1:8000' : '');
const publicSpace = window.location.hostname === 'anti-spoofing.netlify.app'
  ? 'https://laabhgupta-trace-anti-spoofing.hf.space' : '';
const space = (process.env.REACT_APP_SPACE_URL || publicSpace).replace(/\/+$/, '');
export const hosted = Boolean(space);
const unavailable = 'The free detector is busy or unavailable. Try again later or run Trace locally.';

function encode(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Could not read this file.'));
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.readAsDataURL(file);
  });
}

async function queuedAnalysis(mode, file, text, url, signal, target) {
  const endpoint = space + '/gradio_api/call/analyze';
  const content = mode === 'file' ? await encode(file) : (mode === 'paste' ? text : url).trim();
  const action = mode === 'link' && target !== 'auto' ? 'link-' + target : mode;
  const response = await fetch(endpoint, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
    body: JSON.stringify({ data: [action, content, mode === 'file' ? file.name : ''] }),
  });
  if (!response.ok) throw new Error(response.status === 413 ? 'Try a smaller file.' : unavailable);
  const { event_id: id } = await response.json();
  if (!id) throw new Error(unavailable);
  const events = await fetch(endpoint + '/' + encodeURIComponent(id), { signal });
  if (!events.ok) throw new Error(unavailable);
  // Gradio closes the event stream after completion. Ignore queue heartbeats.
  for (const block of (await events.text()).split(/\r?\n\r?\n/)) {
    if (!/^event: *complete\s*$/m.test(block)) continue;
    const line = block.match(/^data: *(.*)$/m);
    const result = line && JSON.parse(line[1])?.[0];
    if (result?.error) throw new Error(result.error);
    if (result?.kind === 'video' && result.visual?.samples?.length) return result;
    if (result?.verdict && Number.isFinite(result.ai_score)) return result;
  }
  throw new Error(unavailable);
}

export async function analyze(mode, file, text, url, signal, target = 'auto') {
  if (hosted) return queuedAnalysis(mode, file, text, url, signal, target);
  let path, body, headers;
  if (mode === 'file') {
    path = '/predict/';
    body = new FormData();
    body.append('file', file);
  } else {
    path = mode === 'paste' ? '/predict/paste' : '/predict/link';
    headers = { 'Content-Type': 'application/json' };
    body = JSON.stringify(mode === 'paste' ? { text: text.trim() } : { url: url.trim(), target });
  }
  const response = await fetch(base + path, { method: 'POST', headers, body, signal });
  const data = await response.json();
  if (!response.ok || data.error) {
    throw new Error(data.error || (typeof data.detail === 'string' && data.detail) ||
      'Check your input and try again.');
  }
  return data;
}

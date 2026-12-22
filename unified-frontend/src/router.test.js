const originalFetch = global.fetch;
const originalSpace = process.env.REACT_APP_SPACE_URL;
beforeAll(() => { process.env.REACT_APP_SPACE_URL = 'https://demo.hf.space/'; });
afterAll(() => {
  global.fetch = originalFetch;
  if (originalSpace === undefined) delete process.env.REACT_APP_SPACE_URL;
  else process.env.REACT_APP_SPACE_URL = originalSpace;
});

function queue(result) {
  global.fetch = jest.fn()
    .mockResolvedValueOnce({ ok: true, json: async () => ({ event_id: 'job' }) })
    .mockResolvedValueOnce({ ok: true, text: async () =>
      'event: heartbeat\ndata: null\n\nevent: complete\ndata: ' + JSON.stringify([result]) + '\n\n' });
}

test('sends file bytes to the public queue and reads the completion', async () => {
  const { analyze } = require('./router');
  const result = { verdict: 'inconclusive', ai_score: 0.45 };
  queue(result);
  const file = new File(['abc'], 'sample.txt', { type: 'text/plain' });
  expect(await analyze('file', file)).toEqual(result);
  expect(JSON.parse(global.fetch.mock.calls[0][1].body).data).toEqual(['file', 'YWJj', 'sample.txt']);
  expect(global.fetch.mock.calls[1][0]).toEqual('https://demo.hf.space/gradio_api/call/analyze/job');
});

test('displays validation errors from the queue', async () => {
  const { analyze } = require('./router');
  queue({ error: 'HTTPS required' });
  await expect(analyze('link', null, '', ' http://example.com ')).rejects.toThrow('HTTPS required');
  expect(JSON.parse(global.fetch.mock.calls[0][1].body).data).toEqual(['link', 'http://example.com', '']);
});

test('a failed queue event cannot turn into a verdict', async () => {
  const { analyze } = require('./router');
  queue(null);
  global.fetch.mockReset().mockResolvedValueOnce({ ok: true, json: async () => ({ event_id: 'job' }) })
    .mockResolvedValueOnce({ ok: true, text: async () => 'event: error\ndata: null\n\n' });
  await expect(analyze('paste', null, 'a passage')).rejects.toThrow('busy or unavailable');
});

test('sends an explicit hosted link target and accepts separate tracks', async () => {
  const { analyze } = require('./router');
  const video = { kind: 'video', visual: { samples: [{ seconds: 1 }] }, audio: null };
  queue(video);
  const url = 'https://example.org/page';
  expect(await analyze('link', null, '', url, undefined, 'video')).toEqual(video);
  expect(JSON.parse(global.fetch.mock.calls[0][1].body).data).toEqual(['link-video', url, '']);
});

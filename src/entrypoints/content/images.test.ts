import { expect, it } from 'vitest';
import { parseBackgroundUrl } from './images';

it.each([
  ['none', null],
  ['linear-gradient(red, blue)', null],
  ['url("https://a.com/x.png")', 'https://a.com/x.png'],
  ['linear-gradient(red, blue), url("https://a.com/x(1).png")', 'https://a.com/x(1).png'],
  ['url("https://a.com/\\"q\\".png"), url("https://b.com/y.png")', 'https://a.com/"q".png'],
  ['url(https://a.com/x.png)', 'https://a.com/x.png'],
])('parses %s', (input, expected) => {
  expect(parseBackgroundUrl(input)).toBe(expected);
});

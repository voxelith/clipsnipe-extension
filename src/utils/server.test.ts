import { expect, it } from 'vitest';
import { parseServerUrl } from './server';

it('accepts secure addresses', () => {
  expect(parseServerUrl(' clip.example.com ')).toBe('https://clip.example.com');
  expect(parseServerUrl('https://example.com/clip/?a#b')).toBe('https://example.com/clip');
  expect(parseServerUrl('http://localhost:8080/')).toBe('http://localhost:8080');
});

it('refuses addresses that would expose the password', () => {
  expect(() => parseServerUrl('http://clip.example.com')).toThrow('https://');
  expect(() => parseServerUrl('')).toThrow('Enter an address');
});

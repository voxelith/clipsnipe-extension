export default defineContentScript({
  matches: ['http://*/*', 'https://*/*'],
  main() {
    console.info('Content script loaded.');
  },
});

// Manages accounts from the server itself. Run without arguments for help.
import { randomBytes } from 'node:crypto';
import { openStore } from './store.mjs';

const [command, input = ''] = process.argv.slice(2);
const name = input.trim().toLowerCase();
const store = openStore(`${process.env.DATA ?? 'data'}/clipsnipe.db`);

if (command === 'list') {
  console.log(store.listAccounts().join('\n') || 'No accounts');
} else if (command === 'reset-password' && name) {
  const password = randomBytes(12).toString('base64url');
  console.log(await store.setPassword(name, password)
    ? `New password: ${password}\nEvery device was signed out.`
    : 'No such account');
} else if (command === 'delete' && name) {
  console.log(store.deleteAccount(name) ? 'Deleted the account and everything it synced' : 'No such account');
} else {
  console.log('Usage: node accounts.mjs list | reset-password NAME | delete NAME');
}
store.close();

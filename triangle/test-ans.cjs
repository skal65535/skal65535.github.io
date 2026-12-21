'use strict';
const fs   = require('fs');
const path = require('path');

// Load the classic browser scripts in the same scope as test-ans.html.
const vm = require('node:vm');
const context = vm.createContext({ btoa, atob });
for (const filename of ['triangle-core.js', 'triangle-ans-enc.js', 'ans-cases.js']) {
  vm.runInContext(fs.readFileSync(path.join(__dirname, filename), 'utf8'), context, { filename });
}

let pass = 0, fail = 0;
function check(label, got, exp) {
  if (got === exp) { console.log('OK  ' + label); ++pass; }
  else { console.log('FAIL ' + label + '  got=' + got + ' exp=' + exp); ++fail; }
}
context.testANS(check);
console.log(`\n=== ${fail === 0 ? 'ALL PASS' : fail + ' FAILURES'} (${pass} passed) ===`);
process.exit(fail > 0 ? 1 : 0);

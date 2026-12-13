// Run with node --test tests/method.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const { lift, evidence, decide, example } = require('../docs/static/js/method.js');

const cfg = {
  riskPenalty: 1, utilityPenalty: 1, bonus: .5, cost: .5,
  cap: .25, tolerance: .125, opportunity: .5, confidence: .75, margin: .125
};
const base = { contract: true, score: .5, utility: .75 };
const alt = { contract: true, score: .625, utility: .625, risk: .25, opportunity: .5, confidence: .75 };

test('relative height differences are checked over the entire trajectory', () => {
  const late = lift(true);
  const sync = lift(false);
  assert.deepEqual(late.frames[0], sync.frames[0]);
  assert.deepEqual(late.frames.at(-1), sync.frames.at(-1));
  assert.equal(late.maxGap, .1);
  assert.equal(late.pass, false);
  assert.equal(sync.pass, true);
});

test('only active obligations affect contract validity and minimum confidence', () => {
  const row = {
    pass: [true, true, false], confidence: [.9, .8, .1], opportunity: .75,
    risk: [.125, .25, .375], utility: [.375, .5, .625]
  };
  const active = evidence(row, [true, true, false], cfg);
  assert.equal(active.contract, true);
  assert.equal(active.confidence, .8);
  assert.equal(active.risk, .375);
  assert.equal(active.utility, .375);
  assert.equal(active.score, .5625);
  assert.equal(evidence(row, [true, true, true], cfg).contract, false);
});

test('equality passes, but failing any one of the six tests excludes the alternative', () => {
  assert.equal(decide([base, alt], cfg).chosen, 1);
  const failures = [{contract:false}, {risk:.251}, {utility:.624}, {opportunity:.49}, {confidence:.749}, {score:.624}];
  failures.forEach((failure, j) => {
    const d = decide([base, { ...alt, ...failure }], cfg);
    assert.deepEqual(d.checks[1], failures.map((_, i) => i !== j));
    assert.equal(d.chosen, 0);
  });
});

test('rank only eligible alternatives and preserve proposer order for ties', () => {
  const invalid = { ...base, contract: false };
  const blocked = { ...alt, contract: false, score: 1 };
  assert.equal(decide([invalid, blocked], cfg).chosen, null);
  assert.equal(decide([invalid, blocked, alt, alt], cfg).chosen, 2);
  assert.equal(decide([base, blocked, alt, { ...alt, score: .75 }], cfg).chosen, 3);
});

test('the walkthrough changes only the margin condition within each nominal preset', () => {
  for (const valid of [false, true]) {
    const [low, equal, high] = [0, 1, 2].map(i => example(valid, i));
    assert.deepEqual(low.pool, high.pool);
    assert.deepEqual(low, equal);
    assert.equal(equal.chosen, 2);
    assert.equal(high.outcome, valid ? 'Preserve' : 'Abstain');
    assert.deepEqual(high.checks[2], [true, true, true, true, true, false]);
  }
});

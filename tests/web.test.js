// The page and the Python code must give the same score.   node --test tests/web.test.js
import assert from "node:assert";
import { readFileSync } from "node:fs";
import test from "node:test";
import { better, risk, score, WORSE_IF_MORE } from "../web/card.js";

const card = JSON.parse(readFileSync(new URL("../web/card.json", import.meta.url)));

test("400 real customers get the score from Python", () => {
  for (const customer of card.customers) assert.equal(score(card, customer), customer.score);
});

test("every way out is enough", () => {
  let found = 0;
  for (const customer of card.customers) {
    for (const [name, border] of Object.entries(better(card, customer, card.cutoff))) {
      const changed = { ...customer, [name]: WORSE_IF_MORE[name] ? border - 1e-6 : border };
      assert.ok(score(card, customer) < card.cutoff && score(card, changed) >= card.cutoff);
      found++;
    }
  }
  assert.ok(found > 50);
});

test("600 points mean 20 to 1", () => assert.ok(Math.abs(risk(600) - 1 / 21) < 1e-12));

import { better, lost, risk, score } from "./card.js";

const $ = (id) => document.getElementById(id);
const card = await (await fetch("card.json")).json();
const form = $("facts"), field = form.elements;
const css = getComputedStyle(document.documentElement), colour = (name) => css.getPropertyValue(`--${name}`).trim();
const money = (value) => `NT$${Math.round(value).toLocaleString("en")}`, number = (value) => value.toLocaleString("en");
const share = (value) => `${(value * 100).toFixed(1)}%`;
const element = (tag, text) => Object.assign(document.createElement(tag), { textContent: text });

// Payments are very unequal, so the slider is stretched: 0 to 60,000 with small steps at the beginning.
const paidOf = (step) => {
  const value = 60000 * (step / 1000) ** 3, round = value < 1000 ? 10 : 100;
  return Math.round(value / round) * round;
};
const stepOf = (paid) => Math.round(1000 * Math.cbrt(Math.min(paid, 60000) / 60000));

let customer = { late_now: 1, late_before: 0, used: 0.6, paid: 2000, limit: 120000 };

const TITLES = {
  late_now: (c) => (c.late_now === 0 ? "No payment is late" : c.late_now === 1 ? "A payment is one month late" : `A payment is ${c.late_now} months late`),
  late_before: (c) => (c.late_before === 0 ? "Always on time before" : `Late in ${c.late_before} of the 5 months before`),
  used: (c) => `${Math.round(c.used * 100)}% of the limit is used`,
  paid: (c) => `Pays ${money(c.paid)} a month`,
  limit: (c) => `Has a limit of ${money(c.limit)}`,
};
const WAYS = {
  late_now: (border) => (border === 1 ? "no payment were late" : `the payment were less than ${border} months late`),
  used: (border) => `less than ${Math.round(border * 100)}% of the limit were used`,
  paid: (border) => `the average payment were ${money(border)} or more`,
};

function drawScore() {
  field.used_out.value = `${Math.round(customer.used * 100)}%`;
  field.paid_out.value = money(customer.paid);
  field.limit_out.value = money(customer.limit);
  const points = score(card, customer), cutoff = Number($("cut").value), missing = cutoff - points;
  const most = Math.min(...Object.values(card.points).flat());

  const body = document.createElement("tbody");
  const row = (title, value, bar = 0, name = "") => {
    const made = body.insertRow(), head = element("th", title), middle = made.insertCell();
    head.scope = "row";
    made.prepend(head);
    made.className = name;
    middle.className = "bar";
    if (bar) middle.appendChild(document.createElement("i")).style.width = `${bar * 100}%`;
    made.insertCell().textContent = value;
  };
  row("Everybody starts with", card.start);
  for (const [name, p] of Object.entries(lost(card, customer))) row(TITLES[name](customer), p ? `−${-p}` : "0", p / most, p ? "taken" : "");
  row("Score", points, 0, "total");
  $("sum").replaceChildren(body);

  $("decision").className = missing > 0 ? "no" : "yes";
  $("decision").textContent = missing > 0 ? `Refused. ${missing} ${missing === 1 ? "point is" : "points are"} missing.` : `Approved, with ${-missing} points to spare.`;
  const said = [element("p", `Of 100 customers with this score, about ${Math.round(risk(points) * 100)} don't pay their next bill.`)];
  if (missing > 0) {
    const ways = Object.entries(better(card, customer, cutoff));
    said.push(element("p", ways.length ? "It would have been approved if" : "No single change would be enough. The longest bars are the main reasons."));
    if (ways.length) {
      const list = document.createElement("ul");
      list.append(...ways.map(([name, border], n) => element("li", (n ? "or " : "") + WAYS[name](border))));
      said.push(list);
    }
  }
  $("reasons").replaceChildren(...said);
}

// All customers by score, in steps of 10 points

const low = Math.floor(card.scores[0].score / 10) * 10, high = Math.ceil((card.start + 1) / 10) * 10;
const steps = Array.from({ length: (high - low) / 10 }, () => ({ good: 0, bad: 0 }));
for (const { score: s, good, bad } of card.scores) {
  const step = steps[Math.floor((s - low) / 10)];
  step.good += good;
  step.bad += bad;
}

function drawPeople() {
  const canvas = $("people"), pen = canvas.getContext("2d"), sharp = Math.min(devicePixelRatio || 1, 2);
  const width = canvas.clientWidth, height = canvas.clientHeight, bottom = height - 26, room = bottom - 24;
  canvas.width = width * sharp;
  canvas.height = height * sharp;
  pen.scale(sharp, sharp);
  const x = (s) => ((s - low) / (high - low)) * width, tall = Math.max(...steps.map((s) => s.good + s.bad)), cutoff = Number($("cut").value);
  steps.forEach(({ good, bad }, n) => {
    const left = x(low + n * 10) + 1, wide = width / steps.length - 2, b = (bad / tall) * room, g = (good / tall) * room;
    pen.globalAlpha = low + n * 10 + 10 <= cutoff ? 0.4 : 1;
    pen.fillStyle = colour("red");
    pen.fillRect(left, bottom - b, wide, b);
    pen.fillStyle = colour("green");
    pen.fillRect(left, bottom - b - g, wide, g);
  });
  pen.globalAlpha = 1;
  pen.fillStyle = colour("ink");
  pen.fillRect(x(cutoff) - 1.25, 0, 2.5, bottom);
  pen.font = "15px Public, sans-serif";
  pen.textBaseline = "top";
  pen.textAlign = "center";
  const gap = width < 500 ? 100 : 50;
  for (let s = Math.ceil((low + 10) / gap) * gap; s < high - 10; s += gap) pen.fillText(s, x(s), bottom + 7);
  pen.textAlign = "left";
  let at = 2;
  for (const [name, text] of [["green", "paid"], ["red", "didn't pay"]]) {
    pen.fillStyle = colour(name);
    pen.fillRect(at, 2, 12, 12);
    pen.fillStyle = colour("ink");
    pen.fillText(text, at + 18, 0);
    at += 36 + pen.measureText(text).width;
  }
}

function drawLine() {
  const cutoff = Number($("cut").value), sum = { good: 0, bad: 0, lost: 0, stopped: 0 };
  for (const { score: s, good, bad } of card.scores) {
    sum.good += good;
    sum.bad += bad;
    if (s < cutoff) {
      sum.lost += good;
      sum.stopped += bad;
    }
  }
  const all = sum.good + sum.bad, approved = all - sum.lost - sum.stopped;
  $("cut-out").textContent = cutoff;
  $("balance").textContent = (approved ? `${share(approved / all)} are approved, and ${share((sum.bad - sum.stopped) / approved)} of them don't pay. ` : "Nobody is approved. ") +
    `The line stops ${number(sum.stopped)} of ${number(sum.bad)} defaults, and it also refuses ${number(sum.lost)} customers who would have paid.`;
  drawPeople();
  drawScore();
}

function fill() {
  field.late_now.value = Math.min(customer.late_now, 2);
  field.late_before.value = customer.late_before;
  field.used.value = customer.used;
  field.paid.value = stepOf(customer.paid);
  field.limit.value = customer.limit;
}

form.addEventListener("input", ({ target }) => {
  customer = { ...customer, [target.name]: target.name === "paid" ? paidOf(Number(target.value)) : Number(target.value) };
  $("truth").textContent = "";
  drawScore();
});
let next = 0;
$("real").addEventListener("click", () => {
  const { bad, score: _, ...facts } = card.customers[next++ % card.customers.length];
  customer = facts;
  fill();
  drawScore();
  $("truth").textContent = bad ? "In real life, this customer did not pay the next bill." : "In real life, this customer paid the next bill.";
});
Object.assign($("cut"), { min: low, max: card.start + 1, value: card.cutoff });
$("cut").addEventListener("input", drawLine);
fill();
await document.fonts.ready;
drawLine();
new ResizeObserver(drawPeople).observe($("people").parentElement);

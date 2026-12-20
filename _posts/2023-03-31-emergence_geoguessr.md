---
layout: post
title: "Emergence & GeoGuessr"
date: 2023-03-31
---

*Written in March 2023; lightly polished and published in December 2026. For where things ended up, see [this video](https://www.youtube.com/watch?v=dsjSce9vvrM).*

In a [recent episode of Dwarkesh Patel's podcast](https://youtu.be/Yf1o0TQzry8?t=452), Ilya Sutskever said something that stuck with me: "predicting the next token well means that you understand the underlying reality that led to the creation of that token."

I think GeoGuessr is a great illustration of why that's true. Get good enough at a simple prediction task and you end up having to reason about far more than the task seems to ask for.

This matters because we're still bad at predicting what large models will be able to do. [Scaling laws](https://arxiv.org/abs/2001.08361) tell us roughly what loss a model will reach given compute, data, and parameters, but not what it can actually do at that loss. PaLM showed "discontinuous improvements" on tasks that need multi-step reasoning ([paper](https://arxiv.org/abs/2204.02311), [blog](https://ai.googleblog.com/2022/04/pathways-language-model-palm-scaling-to.html)), which kicked off a line of work on *[emergent abilities](https://arxiv.org/pdf/2206.07682.pdf)*. OpenAI managed to predict GPT-4's loss and some of its benchmark scores before training it ([section 3 of the technical report](https://arxiv.org/abs/2303.08774)), which is real progress, but things like [inverse scaling](https://arxiv.org/abs/2211.02011) show how much we still don't understand. With GPT-4 out and people both impressed and [worried](https://futureoflife.org/open-letter/pause-giant-ai-experiments/), it's a question a lot of people are asking.

### What is GeoGuessr?

GeoGuessr drops you somewhere random on Google Street View, and you have to put a pin on the map where you think you are. In the basic version you can move around; harder modes lock you in place so you can only pan the camera, or can't even do that.

Top players have gotten pretty famous streaming the game, and they come across as a little superhuman. Here's Rainbolt, one of the best:

<div class="embed-container">
    <iframe width="560" height="315" src="https://www.youtube.com/embed/I57A_MTGmrk" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

So how does anyone get that good, and what does it say about how much reasoning a "simple" prediction task can demand?

### Flies on the Camera: Features, not Bugs

In an [interview with Wired](https://youtu.be/0p5Eb4OSZCs), Rainbolt walks through what he looks for. Most of it is what you'd expect: utility poles, license plates, road markings, road quality, vegetation, soil.

Focusing on these features alone makes GeoGuessr look like just "predicting location from an image." That's not wrong, but it leaves out an important part of the game: the process of generating Google Street View itself!

Rainbolt and other top players push their performance even further with features that exploit how Street View was captured:

- "North Kyrgyzstan and South Kyrgyzstan were covered by different people, [...] the one in the south was shorter so the reflection of the camera on the mirror was at a different angle."
- "Even picking up on things like what Google coverage they're using. Like 'what year was this country covered in?'"
- "There's an eastern road in North Macedonia where there's dead flies on the camera."

This shows a fascinating leap in the depth of understanding of the problem, and in the kind of reasoning it takes to push performance past a certain level.

Any prediction task has layers of features you can pick up on, from the obvious to the obscure. If scaling laws keep holding, loss keeps going down, and to keep pushing it down a model has to make use of deeper and deeper layers. The limit of that is exactly what Ilya described: "understand[ing] the underlying reality."

### Why this matters

It's hard to say exactly how or when advanced reasoning shows up in large models. But GeoGuessr is a nice reminder of how much can hide inside a simple objective, and how pushing the loss low enough can require real reasoning about the world that produced the data. A low enough loss will start to feel like magic.

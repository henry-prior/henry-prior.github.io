---
title: "Emergence & GeoGuessr"
date: 2023-03-31
---

In a [recent episode of Dwarkesh Patel's podcast](https://youtu.be/Yf1o0TQzry8?t=452), Ilya Sutskever made a pithy statement about the relationship between next-token prediction and complex reasoning: "predicting the next token well means that you understand the underlying reality that led to the creation of that token."

The emergence of capabilities in large models has been a recent topic of interest in the research community, with notable work being Google's Pathways Language Model (PaLM) ([paper](https://arxiv.org/abs/2204.02311) and [blog](https://ai.googleblog.com/2022/04/pathways-language-model-palm-scaling-to.html)) showing "discontinuous improvements" in performance on complex tasks, particularly those which require multi-step reasoning. This specifc phenomenon was also the main topic of followup work by the PaLM authors and others, *[Emergent Abilities of Large Language Models](https://arxiv.org/pdf/2206.07682.pdf)*. While we now have impressive [scaling laws](https://arxiv.org/abs/2001.08361), giving us the ability to predict a model's loss given compute, dataset size, and number of model parameters, the capabilities of a model with a given loss is still difficult to predict. OpenAI was able to make accurate predictions prior to training for both the loss of GPT-4 and its performance on certain benchmarks including a coding task, outlined in [section 3 of their technical report](https://arxiv.org/abs/2303.08774). While this is a step in the right direction, there is much that is still not well understood about the relationship between capabilities and model training, an example being [inverse scaling](https://arxiv.org/abs/2211.02011) which is also referenced by the OpenAI authors.

Researchers and the public alike continue to be impressed with and [concerned by](https://futureoflife.org/open-letter/pause-giant-ai-experiments/) the capabilities of these models, much of which has been sparked by the recent GPT-4 launch. Yet, the conversation around the extent of positive and negative impacts achievable with current model architectures and training procedures remains unclear.

I'd like to present the strategies of human expert GeoGuessr players as support for Ilya's claim that next-token prediction is sufficient for surpassing human performance. I find this to be a compelling example of how performance above a certain threshold requires complex reasoning that extends beyond the ostensible simplicity of the prediction task. If this claim is indeed accurate, I believe it necessitates expanded research on understanding emergent capabilities to allow for safe and predictable outcomes for large-scale releases of future models.

### What is GeoGuessr?

GeoGuessr is an online game where players are placed in a random location from Google StreetView and must place a pin on a map corresponding to where they believe they are. At the most basic level, players can navigate around, but more complex variants involve being locked in place, either only being able to pan the camera or simply looking at a fixed perspective.

The game has garnered significant attention online in recent years as a result of top players streaming and recording their play, showcasing what would seem to be superhuman abilities. An example from a top player, Rainbolt, is shown below.

<div class="embed-container">
    <iframe width="560" height="315" src="https://www.youtube.com/embed/I57A_MTGmrk" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

But how can a human make such accurate predictions? More specifically, what kinds of reasoning are required to make such predictions and what can this tell us about the relationship between performance on a simple prediction task and the ability to reason?

### Flies on the Camera: Features, not Bugs

In an [interview with Wired](https://youtu.be/0p5Eb4OSZCs), Rainbolt discusses various techniques and "features" he uses to make predictions. Most of these are what you might expect: utility poles, license plates, road markings, road quality, vegetation, soil, etc.

Focusing on these features alone frames the GeoGuessr problem as merely "predicting location based on an image." While not incorrect, this leaves out an important aspect of the game: the process of generating Google StreetView itself!

Rainbolt discusses additional features he and other competitors use to push their performance even further which exploit the dynamics of Google StreetView. A few examples, quoted from the video, are:

- "North Kyrgyzstan and South Kyrgyzstan were covered by different people, [...] the one in the south was shorter so the reflection of the camera on the mirror was at a different angle."
- "Even picking up on things like what Google coverage they're using. Like 'what year was this country covered in?'"
- "There's an eastern road in North Macedonia where there's dead flies on the camera."

This shows a fascinating leap in the depth of understanding of the problem and the kind of reasoning that is required to push performance past a certain level. To make my connection with emergent capabilities in large models explicitly: for a given prediction task there are generally various levels of complexity when it comes to the features which can be extracted and reasoned about to improve performance. Assuming that the scaling laws referenced above hold, we can expect continual decreases in the loss of these models. For a loss to be sufficiently small, increasingly complex features and reasoning must be present in the predictions made, and the limit of this is "understand[ing] the underlying reality."

### Final Thoughts on Emergence

While it can be difficult to pinpoint exactly how and why advanced reasoning capabilities emerge in large models, I hope this example shows how much complexity can be contained in a simple prediction objective, predicting location from StreetView, and how pushing the "loss" beyond a certain point can require advanced reasoning. The expert reasoning demonstrated by GeoGuessr players serves as an analogy for emergence, highlighting the potential for models to develop advanced capabilities as they gain deeper understanding of the underlying reality represented in their training data. Our own understanding of the emergence of advanced reasoning capabilities in AI models is crucial for evaluating their potential benefits and drawbacks in future applications.

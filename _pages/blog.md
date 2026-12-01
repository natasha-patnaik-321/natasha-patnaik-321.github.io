---
layout: archive
title: "Blog"
permalink: /blog/
author_profile: true
published: false # hidden until the first real post is ready
---

{% include base_path %}

{% for post in site.posts %}
  {% include archive-single.html %}
{% endfor %}

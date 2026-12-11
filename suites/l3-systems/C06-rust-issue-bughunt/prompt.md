# Bug report: wrong partial included depending on which page was rendered first

This repository is `stencil`, a small templating engine (see `README.md` for the template language and the template name resolution rules). We use it in a web app where one long-lived `Engine` (with a `FileLoader`, or a `MemoryLoader` in our tests) serves every page.

Our templates are organised by section, and each section has its own navigation partial:

```
site/index.html    <header>{% include 'nav.html' %}</header><h1>{{ title }}</h1>
site/nav.html      <a href="/">Home</a> <a href="/blog">Blog</a>
admin/index.html   <header>{% include 'nav.html' %}</header><h1>Admin: {{ title }}</h1>
admin/nav.html     <a href="/admin/users">Users</a> <a href="/logout">Log out</a>
```

Reproduction, with a single engine and context `{"title": "Dash"}`:

```rust
let engine = Engine::new(loader); // loader holds the four files above
engine.render("site/index.html", &ctx)?;
engine.render("admin/index.html", &ctx)?;
```

**Expected:** the README says a relative name in `include` is looked up next to the template containing the tag first, so `admin/index.html` should render

```
<header><a href="/admin/users">Users</a> <a href="/logout">Log out</a></header><h1>Admin: Dash</h1>
```

**Actual:** `admin/index.html` renders with the *public* navigation:

```
<header><a href="/">Home</a> <a href="/blog">Blog</a></header><h1>Admin: Dash</h1>
```

If `admin/index.html` is rendered first, it is correct, and then `site/index.html` shows the admin links instead. After a restart, whichever section is visited first decides which nav everyone gets. A brand-new `Engine` per request makes the problem go away, but that is too slow for us.

Please fix the engine so that a template name always resolves according to the README rules, no matter what the same engine rendered earlier or elsewhere in the same render. That applies to every way one template can reference another, not just the case above. Keep the existing behaviour otherwise intact, including the caching guarantees the README and the existing tests describe (a repeated render must not probe the loader again). All existing tests must keep passing; please add a regression test.

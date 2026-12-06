# Alexa+ add-on listing (draft)

Fill in what is in [brackets]. Amazon tests every claim, so keep it to what the server does.
The add-on listing is separate from `alexa/skill-package/skill.json`, which is for the older custom skill.

**Name:** Knots
**Short description:** Suggests a film, series, documentary, video or paper that matches what you are curious about, with a reason.
**Long description:** Tell Knots a subject you have been thinking about, such as free will or black holes, and it
suggests things to watch, read and explore, each with a short reason. Knots knows a prepared list of subjects; if it has
nothing on yours it will say so. Picks come from TMDB, arXiv, OpenAlex and YouTube. Say "good pick" or "not for me" to rate a pick.
This product uses the TMDB API but is not endorsed or certified by TMDB.
**Example phrases:** "What should I watch about free will?" / "Recommend a documentary on black holes" / "What should I explore today?"
**Keywords:** recommendations, films, documentaries, research papers, learning
**Category:** [closest of Amazon's categories; Amazon may reassign it]
**Locale/countries:** [en-US to begin with; Amazon wants the language to match the locale]
**Privacy policy URL:** https://[your-domain]/privacy
**Terms of use URL:** https://[your-domain]/terms
**Test instructions for reviewers:** Ask "what should I watch about [one of your indexed subjects]". Then say "good pick".
Then ask about something unusual to see the "I don't have picks on that yet" reply. Reviewers need a subject that is in your index.
**Permission prompt (one-time, before first use):** Knots uses what you say to choose picks. It keeps a record of picks shown
and your good/not-for-me answers. Say "forget me" any time to delete it.

Do not put prices in the listing, link to outside purchase pages, or use studio, Alexa or Amazon names as keywords.

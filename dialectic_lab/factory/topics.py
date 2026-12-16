"""Curated 270+ modern topic matrix across 6 domains x 6 rotating rhetorical archetypes for Track B."""

from __future__ import annotations

ARCHETYPES: list[dict[str, str]] = [
    {
        "id": "anecdote_reversal",
        "name": "Concrete Scene or Absurd Joke -> Hegelian Reversal",
        "instruction": (
            "Open immediately with a vivid concrete scene, everyday absurdity, or dry paradox/joke "
            "(never an abstract definition). Let that concrete detail carry the reader into a sudden "
            "Hegelian-Lacanian inversion. Target 160-230 words."
        ),
    },
    {
        "id": "provocative_question",
        "name": "Counter-Intuitive Thesis Question",
        "instruction": (
            "Open with a sharp, counter-intuitive question that flips conventional wisdom upside down "
            "(e.g. 'Why do we actually prefer...?' or 'What if the real purpose of... is the exact opposite?'). "
            "Unpack the hidden libidinal payoff (jouissance / superego / fantasy). Target 150-220 words."
        ),
    },
    {
        "id": "close_visual_reading",
        "name": "Close Formal Reading of a Specific Detail",
        "instruction": (
            "Zoom into ONE specific formal detail—a camera cut, a UI button, a typography choice, an "
            "architectural element, or a verbal tic—and treat it as the Lacanian symptom that betrays "
            "the entire ideological edifice. Target 170-240 words."
        ),
    },
    {
        "id": "micro_take",
        "name": "Razor-Sharp Micro-Dissection",
        "instruction": (
            "Write a tight, single-paragraph or ultra-compact two-paragraph dissection (85-125 words total). "
            "Zero throat-clearing, zero wasted adjectives; hit one lethal dialectical twist and stop cold."
        ),
    },
    {
        "id": "deep_theory",
        "name": "Deep Conceptual Architecture (Hegel + Lacan)",
        "instruction": (
            "Deploy a rigorous theoretical argument explicitly mobilizing Hegelian negation of negation, "
            "parallax gap, ontological incompleteness, or the Lacanian triad (Imaginary/Symbolic/Real) "
            "applied directly to the concrete subject. Target 230-310 words."
        ),
    },
    {
        "id": "dialectical_pairing",
        "name": "Apparent Opposites = Same Deadlock",
        "instruction": (
            "Open by juxtaposing two cultural figures or phenomena that appear to be mortal enemies, then "
            "demonstrate why they are strictly two complementary sides of the exact same ideological "
            "fantasy or structural deadlock. Target 160-230 words."
        ),
    },
]

# Format: (domain, subject_prompt, fts_grounding_terms)
RAW_TOPICS: list[tuple[str, str, str]] = [
    # --- DOMAIN 1: STARTUPS, AI & SILICON VALLEY (50) ---
    ("tech", "Dissect Silicon Valley's 'Effective Altruism' and billionaire longtermism.", "beautiful soul ideology cynicism"),
    ("tech", "Critique AI 'alignment' safety manifestos signed by the very labs racing to deploy AGI.", "cynical reason big other law"),
    ("tech", "Analyze 'Build in Public' indie-hacker Twitter/X threads documenting every Stripe dollar.", "gaze big other ego ideal"),
    ("tech", "Dissect LinkedIn 'I am humbled and thrilled to announce' career update posts.", "symbolic mandate obscene superego"),
    ("tech", "Critique Y Combinator demo-day decks promising to 'democratize' luxury or finance.", "quilting point commodity fetishism"),
    ("tech", "Analyze 'AI Agent' startups selling autonomous employees who 'never sleep and never complain'.", "master slave labor commodity"),
    ("tech", "Dissect Apple Vision Pro ads showing a father filming his kids through a $3,500 headset.", "virtual reality fantasy real"),
    ("tech", "Critique Silicon Valley longevity cults like Bryan Johnson's Blueprint protocol.", "drive desire immortality death"),
    ("tech", "Analyze 'vibe coding' and no-code platforms promising software without understanding code.", "interpassivity symbolic efficiency"),
    ("tech", "Dissect corporate 'Return to Office' memos framed around 'spontaneous hallway collaboration'.", "big other authority surveillance"),
    ("tech", "Critique OpenAI/tech 'non-profit mission' structures converting into capped-profit monopolies.", "cynical reason fetishistic disavowal"),
    ("tech", "Analyze subscription fatigue: owning nothing from heated car seats to Adobe PDFs.", "commodity fetishism surplus enjoyment"),
    ("tech", "Dissect 'Quiet Quitting' panic pieces written by CEOs and business magazines.", "ideology superego enjoyment duty"),
    ("tech", "Critique 'Founder Mode' essays celebrating micromanagement as heroic genius.", "master signifier authority father"),
    ("tech", "Analyze productivity YouTubers selling Notion templates to manage your entire life.", "obsessional neurotic big other"),
    ("tech", "Dissect 'AI Therapist' apps promising judgment-free 24/7 emotional validation.", "transference big other analyst"),
    ("tech", "Critique tech giants building luxury doomsday bunkers in New Zealand and Hawaii.", "fantasy catastrophe real apocalypse"),
    ("tech", "Analyze 'zero-inbox' and calendar-blocking obsession among knowledge workers.", "drive repetition obsessional"),
    ("tech", "Dissect venture capital's pivot from 'crypto/web3' to 'metaverse' to 'generative AI' in 36 months.", "quilting point sublime object"),
    ("tech", "Critique Slack's green 'active' dot and mouse-jiggler hardware startups.", "gaze panopticon symbolic"),
    ("tech", "Analyze 'unlimited PTO' policies at tech companies where employees take fewer vacations.", "superego prohibition enjoyment"),
    ("tech", "Dissect 'AI girlfriend / digital twin' influencers charging fans per minute of chat.", "objet a fantasy courtly love"),
    ("tech", "Critique GitHub contribution green-square streaks and gamified coding labor.", "drive repetition surplus enjoyment"),
    ("tech", "Analyze 'move fast and break things' mutating into 'responsible innovation' PR.", "cynical reason ideology law"),
    ("tech", "Dissect Google/Meta 'campus perks' (free kombucha, nap pods, laundry) designed so you never leave.", "ideology enjoyment surplus"),
    ("tech", "Critique 'algorithmic transparency' dashboards that explain nothing while calming regulators.", "fetishistic disavowal big other"),
    ("tech", "Analyze 'digital nomad' visa programs turning local housing markets into co-living hostels.", "globalization antagonism theft"),
    ("tech", "Dissect SaaS 'freemium' dark patterns and 7-step cancellation flows.", "obscene underside law symbolic"),
    ("tech", "Critique Strava fitness tracking where a run 'didn't happen' unless uploaded to the feed.", "big other gaze interpassivity"),
    ("tech", "Analyze 'prompt engineering' hype and the fantasy of commanding machines with magic words.", "master signifier symbolic"),
    ("tech", "Dissect humanoid robot demos (Tesla Optimus, Figure) staged as domestic servants.", "uncanny real automaton"),
    ("tech", "Critique corporate 'hackathons' where employees volunteer weekends to build free IP.", "superego enjoyment exploitation"),
    ("tech", "Analyze Substack's 'independent media' promise turning writers into solo subscription hustlers.", "ideology freedom commodity"),
    ("tech", "Dissect 'synthetic data' — AI models training on their own outputs in a closed loop.", "symbolic real void"),
    ("tech", "Critique smart mirrors and Peloton leaderboards turning home workouts into competitive telemetry.", "gaze superego drive"),
    ("tech", "Analyze tech IPO roadshows where unprofitable startups sell 'total addressable market' fantasies.", "sublime object fantasy"),
    ("tech", "Dissect 'data is the new oil' rhetoric and privacy consent banners nobody reads.", "cynical reason ideology"),
    ("tech", "Critique 'AI-generated dead relatives' grief-tech startups.", "mourning real symbolic trauma"),
    ("tech", "Analyze 'micro-dosing psychedelics' in Silicon Valley to boost quarterly coding output.", "transgression ideology capitalism"),
    ("tech", "Dissect open-source maintainers burning out while trillion-dollar clouds monetize their code.", "antagonism surplus labor"),
    ("tech", "Critique 'cold plunge' and 4 AM dopamine-fasting executive morning routines.", "asceticism superego enjoyment"),
    ("tech", "Analyze Uber/Careem dynamic surge pricing framed as 'neutral market equilibrium'.", "commodity fetishism ideology"),
    ("tech", "Dissect corporate 'AI Ethics Boards' that hold zero veto power over product launches.", "interpassivity beautiful soul"),
    ("tech", "Critique 'gamified investing' apps like Robinhood throwing confetti when retail traders lose money.", "jouissance drive casino"),
    ("tech", "Analyze 'digital detox' dumbphones sold for $600 to affluent tech workers.", "fetishism negation commodity"),

    # --- DOMAIN 2: CINEMA & TELEVISION (50) ---
    ("cinema", "Dissect Alfred Hitchcock's Vertigo (1958) and the tragedy of remaking the beloved object.", "vertigo objet a fantasy"),
    ("cinema", "Analyze Andrei Tarkovsky's Stalker (1979) and the Room that grants your deepest unconscious wish.", "desire fantasy real"),
    ("cinema", "Critique Christopher Nolan's Inception (2010) and the myth of planting an idea in the unconscious.", "dream fantasy real"),
    ("cinema", "Analyze Fight Club (1999): why beating oneself up is the first step toward breaking symbolic servitude.", "fight club act master"),
    ("cinema", "Dissect David Lynch's Mulholland Drive (2001) and the collapse of Hollywood fantasy into the Real.", "lynch fantasy real gaze"),
    ("cinema", "Analyze Stanley Kubrick's Eyes Wide Shut (1999) and the terror of discovering your partner's fantasy.", "fantasy sexual relationship real"),
    ("cinema", "Critique The Truman Show (1998) as the ultimate allegory of late-capitalist suburban reality.", "truman show real symbolic"),
    ("cinema", "Dissect Severance (Apple TV+): splitting the worker's memory into 'innie' and 'outie'.", "split subject cogito alienation"),
    ("cinema", "Analyze Succession (HBO) and why audiences root for billionaire monsters who despise them.", "cynical reason obscene father"),
    ("cinema", "Critique Squid Game (Netflix): anti-capitalist spectacle consumed as global binge-entertainment.", "ideology commodity enjoyment"),
    ("cinema", "Dissect Her (2013): falling in love with an OS that simultaneously loves 8,316 other users.", "objet a fantasy courtly love"),
    ("cinema", "Analyze Ex Machina (2014): why Ava passes the Turing test only when she manipulates desire.", "gaze desire real"),
    ("cinema", "Critique Arrival (2016) and the fantasy that learning an alien language heals human trauma.", "symbolic time trauma"),
    ("cinema", "Dissect The Dark Knight (2008): why Gotham needs Batman to lie about Harvey Dent.", "noble lie symbolic law"),
    ("cinema", "Analyze Taxi Driver (1976) and Travis Bickle's psychotic passage from voyeur to 'savior'.", "act psychosis gaze"),
    ("cinema", "Critique Everything Everywhere All at Once (2022) and multiverse nihilism resolved by family hugs.", "parallax real ideology"),
    ("cinema", "Dissect Triangle of Sadness (2022) and the limits of satirizing billionaires for festival audiences.", "cynical reason ideology"),
    ("cinema", "Analyze The Zone of Interest (2023): domestic bourgeois bliss right over the wall of Auschwitz.", "obscene underside trauma real"),
    ("cinema", "Critique Poor Things (2023) as a dialectical fable of female emancipation vs. male fantasy.", "sexual difference feminine"),
    ("cinema", "Dissect Oldboy (2003) and the Lacanian curse of getting the exact truth you demanded.", "trauma real truth"),
    ("cinema", "Analyze Solaris (1972): the ocean that materializes the dead beloved as an unbearable Real.", "real trauma objet a"),
    ("cinema", "Critique Black Mirror as 'techno-horror' that secretly reassures viewers nothing political can change.", "ideology fantasy catastrophe"),
    ("cinema", "Dissect Children of Men (2006) and the background details carrying more truth than the plot.", "parallax gaze real"),
    ("cinema", "Analyze American Psycho (2000): the yuppie business-card scene as pure Lacanian gaze.", "commodity fetishism gaze"),
    ("cinema", "Critique Avatar (2009): white-savior anti-imperialism packaged as $2B IMAX escapism.", "ideology fantasy other"),
    ("cinema", "Dissect The Menu (2022): haute cuisine as death drive and culinary nihilism.", "drive jouissance commodity"),
    ("cinema", "Analyze Anatomy of a Fall (2023): why the courtroom cannot tolerate undecidable domestic truth.", "symbolic law truth"),
    ("cinema", "Critique The White Lotus (HBO): rich-people satire that doubles as luxury resort tourism porn.", "cynical reason enjoyment"),
    ("cinema", "Dissect Get Out (2017): liberal 'I would have voted for Obama a third time' racism.", "cynical reason theft enjoyment"),
    ("cinema", "Analyze There Will Be Blood (2007): Daniel Plainview's pure capitalist drive vs. Eli's false piety.", "drive capitalism religion"),
    ("cinema", "Critique Interstellar (2014): 'love transcends dimensions' as Hollywood's retreat from cosmic void.", "failed absolute void real"),
    ("cinema", "Dissect Caché / Hidden (2005): the anonymous surveillance tape with no sender.", "gaze big other guilt"),
    ("cinema", "Analyze The Lobster (2015): enforced coupling vs. enforced singleness as twin biopolitical laws.", "superego law desire"),
    ("cinema", "Critique Spider-Man / Marvel multiverse movies recycling nostalgia into endless IP loops.", "drive repetition nostalgia"),
    ("cinema", "Dissect Persona (1966) by Ingmar Bergman: the actress who chooses absolute silence.", "symbolic void subject"),
    ("cinema", "Analyze Nightcrawler (2014): Lou Bloom as the purest embodiment of entrepreneurial sociopathy.", "ideology neoliberal drive"),
    ("cinema", "Critique Don't Look Up (2021): liberal climate satire that flatters the viewer's helplessness.", "beautiful soul cynicism"),
    ("cinema", "Dissect Tár (2022): the collision between high-art mastery and institutional cancel culture.", "master signifier authority"),
    ("cinema", "Analyze Andor (Star Wars): why bureaucracy and prison labor felt more radical than lightsabers.", "ideology law rebellion"),
    ("cinema", "Critique Past Lives (2023): the Lacanian fantasy of 'the road not taken' preserving desire.", "objet a fantasy desire"),
    ("cinema", "Dissect Synecdoche, New York (2008): building a 1:1 theatrical replica of your own life.", "symbolic real mirror"),
    ("cinema", "Analyze The Banshees of Inisherin (2022): cutting off one's own fingers as a radical Bartleby-like Act.", "act negation drive"),
    ("cinema", "Critique Saltburn (2023): class envy reframed as aristocratic aesthetic gothic.", "theft enjoyment class"),
    ("cinema", "Dissect Eternal Sunshine of the Spotless Mind (2004): why erasing trauma only repeats it.", "repetition drive trauma"),
    ("cinema", "Analyze Twin Peaks: The Return (2017) and the refusal to give viewers nostalgic closure.", "real nostalgia fantasy"),

    # --- DOMAIN 3: LUXURY, ADS, CONSUMER CULTURE & URBANISM (45) ---
    ("culture", "Dissect 'Quiet Luxury' ($3,000 logo-free cashmere) vs. loud monogram streetwear.", "commodity fetishism gaze"),
    ("culture", "Critique luxury airport VIP lounges promising 'serenity' above crowded boarding gates.", "antagonism space fantasy"),
    ("culture", "Analyze Dubai's indoor ski slope inside a desert mall as a symptom of postmodern nature.", "nature real virtual"),
    ("culture", "Dissect 'decaf coffee, sugar-free soda, alcohol-free beer' — products stripped of their dangerous kernel.", "coffee without cream jouissance"),
    ("culture", "Critique Kinder Surprise eggs: why the cheap plastic toy inside matters more than the chocolate.", "objet a surplus enjoyment"),
    ("culture", "Analyze 'unboxing' YouTube videos where millions watch strangers open luxury gadgets.", "interpassivity gaze enjoyment"),
    ("culture", "Dissect 'minimalist' Instagram aesthetics requiring $40,000 of designer empty space.", "fetishism void commodity"),
    ("culture", "Critique fast-fashion brands (Zara/H&M) launching 'Conscious Eco-Collections'.", "cynical reason ideology"),
    ("culture", "Analyze luxury watch ads: 'You never actually own a Patek Philippe, you merely look after it for the next generation.'", "symbolic inheritance big other"),
    ("culture", "Dissect 'bespoke' and 'curated' slapped onto mass-produced apartments and salad bowls.", "quilting point signifier"),
    ("culture", "Critique gated 'master-planned communities' named after Mediterranean villages in the desert.", "fantasy simulacrum real"),
    ("culture", "Analyze 'self-care' luxury skincare routines marketed as feminist resistance.", "superego enjoyment ideology"),
    ("culture", "Dissect Black Friday and 11.11 flash-sale countdown timers.", "drive jouissance commodity"),
    ("culture", "Critique 'authentic local experiences' sold by Airbnb to tourists pricing locals out.", "theft enjoyment fantasy"),
    ("culture", "Analyze Ozempic and GLP-1 appetite-suppressing drugs as late-capitalist control of drive.", "drive desire body"),
    ("culture", "Dissect luxury car commercials showing SUVs conquering empty mountains while buyers sit in traffic.", "fantasy real ideology"),
    ("culture", "Critique 'VIP fast-track' queues at theme parks and concerts that monetize everyone else's wait.", "antagonism surplus class"),
    ("culture", "Analyze influencer 'Day in My Life' vlogs turning ordinary breakfast into aspirational labor.", "gaze ego ideal commodity"),
    ("culture", "Dissect 'limited edition drops' (sneakers, Stanley cups, Labubu dolls) creating manufactured scarcity.", "objet a desire sublime"),
    ("culture", "Critique corporate 'pride month' or 'women's day' rainbow-logo campaigns that vanish July 1.", "cynical reason big other"),
    ("culture", "Analyze high-end 'rustic' restaurants charging $80 for peasant bread and bone broth.", "negation commodity nostalgia"),
    ("culture", "Dissect 'manifestation' and 'abundance mindset' coaches selling spiritualized neoliberalism.", "ideology superego guilt"),
    ("culture", "Critique luxury yacht expos and private-jet 'carbon offset' checkboxes.", "interpassivity beautiful soul"),
    ("culture", "Analyze ASMR whispering videos and mukbang eating streams.", "interpassivity voice drive"),
    ("culture", "Dissect 'blind box' collectibles and gacha games as pure Lacanian partial-object machines.", "objet a drive repetition"),
    ("culture", "Critique 'heritage' luxury brands staging fashion shows inside ancient monuments.", "sublime object symbolic"),
    ("culture", "Analyze 'thrift-flipping' and vintage workwear (Carhartt) sold for $400 in boutique districts.", "class fetishism signifier"),
    ("culture", "Dissect 'smart city' promotional renders (like NEOM / The Line) with zero dirt, weather, or friction.", "real fantasy utopia"),
    ("culture", "Critique 'buy now, pay later' (Tabby/Klarna) splitting a pair of sneakers into 4 painless installments.", "fetishistic disavowal debt"),
    ("culture", "Analyze 'reaction videos' where viewers watch someone else laugh or cry at a movie.", "interpassivity canned laughter"),
    ("culture", "Dissect 'organic, artisanal, small-batch' water and salt sold at 10x markup.", "commodity fetishism surplus"),
    ("culture", "Critique airline 'business class' curtains separating passengers by three inches of polyester.", "symbolic boundary class"),
    ("culture", "Analyze wedding photography packages staged for Instagram rather than the actual ceremony.", "big other gaze symbolic"),
    ("culture", "Dissect 'co-working spaces' with neon signs reading 'Do What You Love' above hot-desks.", "superego enjoyment labor"),
    ("culture", "Critique 'revenge travel' and bucket-list tourism collecting monuments like Pokémon.", "drive gaze desire"),
    ("culture", "Analyze celebrity 'apology videos' filmed in grey hoodies with carefully rehearsed sighs.", "big other cynical reason"),
    ("culture", "Dissect 'anti-aging' creams promising to 'reverse time' while banning visible mortality.", "real death fantasy"),
    ("culture", "Critique 'subscription box' curation services choosing your clothes and books for you.", "interpassivity choice"),
    ("culture", "Analyze 'quiet quitting' vs 'hustle culture' TikTok aesthetics.", "dialectic ideology superego"),
    ("culture", "Dissect 'eco-luxury' Maldives resorts that require a 14-hour flight and a seaplane.", "cynical reason disavowal"),

    # --- DOMAIN 4: POLITICS, IDEOLOGY & SOCIETY (45) ---
    ("politics", "Dissect 'post-ideological technocracy': politicians claiming 'there is no left or right, only data'.", "cynical reason ideology"),
    ("politics", "Critique why 'fake news' fact-checkers fail to change conspiracy theorists' minds.", "fetishistic disavowal fantasy"),
    ("politics", "Analyze nationalist nostalgia for a 'pure Golden Age' that historically never existed.", "theft enjoyment nation"),
    ("politics", "Dissect corporate DEI training modules that avoid ever mentioning unions or wages.", "ideology class antagonism"),
    ("politics", "Critique the 'Beautiful Soul' of online outrage: tweeting moral fury while changing nothing.", "beautiful soul hegel"),
    ("politics", "Analyze why populist strongmen grow *more* popular when caught lying or acting vulgar.", "obscene father superego"),
    ("politics", "Dissect 'cancel culture' as a decentralized digital lynch mob wearing the mask of therapy-speak.", "superego big other law"),
    ("politics", "Critique billionaire philanthropy (charity galas & foundations) fixing problems created by tax avoidance.", "beautiful soul charity ideology"),
    ("politics", "Analyze 'forced choice' in modern democracies: you are free to choose, provided you choose the right option.", "forced choice symbolic"),
    ("politics", "Dissect 'doomscrolling' geopolitical catastrophe at 2 AM from a warm bed.", "jouissance drive impotence"),
    ("politics", "Critique 'multicultural tolerance' that loves the Other's food and music while fearing their actual values.", "other enjoyment tolerance"),
    ("politics", "Analyze why modern workplaces replace explicit bosses with 'flat hierarchies' and peer reviews.", "big other superego master"),
    ("politics", "Dissect 'housing as an investment asset' vs 'housing as shelter' as an irreducible parallax gap.", "parallax antagonism commodity"),
    ("politics", "Critique 'resilience' workshops telling underpaid nurses and teachers to manage stress better.", "ideology superego guilt"),
    ("politics", "Analyze the obsession with 'authenticity' in electoral politics where every gesture is focus-grouped.", "big other gaze cynicism"),
    ("politics", "Dissect 'cancel your Netflix and skip avocado toast' personal-finance austerity lectures.", "ideology guilt superego"),
    ("politics", "Critique 'carbon footprint' calculators invented by oil companies to individualize systemic emissions.", "beautiful soul ideology"),
    ("politics", "Analyze why internet comment sections turn minor disagreements into existential tribal warfare.", "theft enjoyment other"),
    ("politics", "Dissect 'meritocracy' exams and elite university admissions as ideological laundering of inherited privilege.", "quilting point ideology"),
    ("politics", "Critique 'safe spaces' and 'trigger warnings' colliding with the impossibility of a trauma-free world.", "real trauma symbolic"),
    ("politics", "Analyze 'the end of history' thesis after 1989 and its violent return in the 2020s.", "hegel history real"),
    ("politics", "Dissect 'algorithmic policing' and credit-score social sorting framed as unbiased math.", "big other law real"),
    ("politics", "Critique 'boycott apps' that let consumers outsource political agency to barcode scanning.", "interpassivity commodity"),
    ("politics", "Analyze 'nostalgia politics' (Make X Great Again) across both right-wing and left-wing movements.", "fantasy lost object"),
    ("politics", "Dissect why bureaucratic Kafkaesque forms persist even after every government portal goes digital.", "big other obscene law"),
    ("politics", "Critique 'free speech absolutism' owned by billionaires controlling algorithmic visibility.", "forced choice ideology"),
    ("politics", "Analyze 'expat' vs 'immigrant' as a pure class signifier in globalized cities like Dubai and London.", "master signifier class"),
    ("politics", "Dissect 'corporate personhood' — corporations enjoying human rights without human mortality.", "symbolic law commodity"),
    ("politics", "Critique 'citizen journalism' on X/TikTok collapsing into outrage-monetized spectacle.", "gaze drive jouissance"),
    ("politics", "Analyze why revolutions so often recreate the exact bureaucratic terror they overthrew.", "hegel terror negation"),
    ("politics", "Dissect 'mandatory fun' corporate team-building retreats and trust-falls.", "superego enjoyment obscene"),
    ("politics", "Critique 'ethical AI' treaties signed between competing superpowers racing for military drones.", "cynical reason law"),
    ("politics", "Analyze 'generational warfare' (Boomers vs Millennials vs Gen Z) as a decoy hiding class antagonism.", "antagonism ideology class"),
    ("politics", "Dissect 'therapy-speak' ('boundaries', 'toxic', 'gaslighting') colonizing ordinary romantic conflict.", "symbolic other desire"),
    ("politics", "Critique 'humanitarian warfare' and precision-drone PR framing violence as surgical compassion.", "beautiful soul obscene"),
    ("politics", "Analyze why people fiercely defend billionaires online who wouldn't notice if they vanished.", "fantasy identification desire"),
    ("politics", "Dissect 'voting with your wallet' as the final surrender of citizenship to consumerism.", "ideology commodity choice"),
    ("politics", "Critique 'transparency' movements (leaks, bodycams) that expose corruption yet trigger zero change.", "cynical reason fetishism"),
    ("politics", "Analyze 'border walls' and high-tech visa regimes alongside frictionless global capital flows.", "antagonism parallax global"),
    ("politics", "Dissect 'workplace family' rhetoric right before a private-equity restructuring.", "ideology obscene master"),

    # --- DOMAIN 5: PHYSICS, CONSCIOUSNESS & SCIENCE (40) ---
    ("physics", "Dissect the Copenhagen interpretation of quantum mechanics through Hegel's ontologically incomplete reality.", "quantum ontological incompleteness hegel"),
    ("physics", "Critique the 'Many-Worlds Interpretation' as a desperate refusal to accept real void and contingency.", "quantum failed absolute parallax"),
    ("physics", "Analyze 'Quantum Mysticism' podcasts using wave-function collapse to sell manifestation courses.", "quantum ideology fantasy"),
    ("physics", "Dissect the 'Hard Problem of Consciousness' — why subjectivity is a gap in nature, not a magical substance.", "cogito void brain parallax"),
    ("physics", "Critique 'Mind Uploading' and digital immortality startups promising to copy your connectome to AWS.", "wired brain cogito immortality"),
    ("physics", "Analyze the 'Turing Test' backwards: not whether machines pass as human, but how humans become mechanical.", "symbolic machine subject"),
    ("physics", "Dissect 'Free Will is an Illusion' pop-neuroscience (Sapolsky / Libet experiments) through Hegel and Kant.", "freedom determinism kant hegel"),
    ("physics", "Critique 'Transhumanism' and the dream of abolishing human finitude, aging, and sexual difference.", "failed absolute finitude sex"),
    ("physics", "Analyze the 'Parallax Gap' between looking at a living human face and scanning its firing neurons in an fMRI.", "parallax brain mind gap"),
    ("physics", "Dissect 'Dark Matter' and 'Dark Energy' as the Real resisting our cosmological Symbolic equations.", "real void cosmology"),
    ("physics", "Critique 'Fine-Tuning' arguments for the universe as a smuggled return of the cosmic Big Other.", "big other god contingency"),
    ("physics", "Analyze 'Emergence' in complex systems — how quantitative chaos flips dialectically into a new qualitative order.", "hegel negation emergence"),
    ("physics", "Dissect 'Information Theory' claims that 'the universe is made of bits' (It from Bit).", "symbolic real virtual"),
    ("physics", "Critique 'Evolutionary Psychology' reducing every historical institution and romance to Pleistocene genes.", "ideology nature biology"),
    ("physics", "Analyze 'Artificial General Intelligence' doom prophecies as secularized Christian apocalypse.", "apocalypse big other fantasy"),
    ("physics", "Dissect 'Wave-Particle Duality' as an irreducible parallax rather than two halves of a hidden whole.", "parallax quantum gap"),
    ("physics", "Critique 'Integrated Information Theory' and panpsychism turning consciousness into cosmic fairy dust.", "cogito void materialism"),
    ("physics", "Analyze 'Black Hole Information Paradox' and the horror of absolute ontological erasure.", "void real absolute"),
    ("physics", "Dissect 'Predictive Processing' neuroscience (the brain as a hallucination machine) alongside Lacanian fantasy.", "fantasy real perception"),
    ("physics", "Critique 'Bayesian Rationalism' (LessWrong culture) pretending human desire can be reduced to probability updates.", "desire drive rationalism"),
    ("physics", "Analyze 'Quantum Computing' hype as the new sublime object of venture capital.", "sublime object quantum"),
    ("physics", "Dissect 'Entropy and the Heat Death of the Universe' vs Freud's Death Drive.", "death drive repetition"),
    ("physics", "Critique 'CRISPR designer babies' and the fantasy of editing out human imperfection and contingency.", "contingency real genetic"),
    ("physics", "Analyze 'Gödel's Incompleteness Theorem' as a formal mirror of Lacan's 'there is no Big Other'.", "big other incomplete symbolic"),
    ("physics", "Dissect 'Time' in relativity (the Block Universe) vs the lived Hegelian retroactive temporality of the Act.", "retroactive time hegel act"),
    ("physics", "Critique 'Brain-to-Brain Telepathy' experiments and why transparent minds would destroy intimacy.", "wired brain symbolic language"),
    ("physics", "Analyze 'Schrödinger's Cat' not as human ignorance, but as reality hesitating before symbolic registration.", "quantum registration symbolic"),
    ("physics", "Dissect 'The Anthropocene' — the moment 'Nature' stops functioning as a stable external background.", "nature ecology real"),
    ("physics", "Critique 'Space Colonization' (Elon Musk's Mars city) as escaping earthly antagonism instead of solving it.", "fantasy antagonism escape"),
    ("physics", "Analyze 'Placebo Effect' in medicine: why a symbolic ritual produces real physiological change.", "symbolic real body"),
    ("physics", "Dissect 'Mirror Neurons' hype claiming empathy is hardwired biology rather than fragile symbolic struggle.", "imaginary mirror other"),
    ("physics", "Critique 'Singularity' timelines predicting exponential bliss while ignoring basic social reproduction.", "failed absolute ideology"),
    ("physics", "Analyze 'Symmetry Breaking' in early cosmology as the physical analogue of Hegel's 'less than nothing'.", "less than nothing void hegel"),
    ("physics", "Dissect 'Phantom Limb Syndrome' as proof that the body is structured by an Imaginary-Symbolic map.", "body real imaginary"),
    ("physics", "Critique 'Sleep Science' apps turning unconscious rest into a competitive optimization KPI.", "unconscious drive superego"),

    # --- DOMAIN 6: UNDERGROUND MUSIC, ART & SUBCULTURE (45) ---
    ("music", "Dissect Berghain's notoriously opaque door policy as an inscrutable Lacanian 'Che vuoi?' machine.", "che vuoi big other gaze"),
    ("music", "Critique 'no-phone stickers on club cameras' turning temporary presence into a new status flex.", "gaze big other transgression"),
    ("music", "Analyze Spotify's 'Discover Weekly' and algorithmic mood playlists ('Chill Beats to Study To') flattening music into sonic wallpaper.", "interpassivity commodity drive"),
    ("music", "Dissect 'Boiler Room' DJ sets where the crowd performs ecstatic dancing directly into the livestream camera.", "gaze big other enjoyment"),
    ("music", "Critique vinyl record revivals where people buy $45 colored pressings to display unopened on shelves.", "commodity fetishism objet a"),
    ("music", "Analyze industrial / hypnotic techno's relentless 135 BPM 4/4 kick drum as pure Lacanian Death Drive.", "drive repetition jouissance"),
    ("music", "Dissect 'Burning Man' — billionaires flying private jets to a temporary anti-capitalist gift economy in the desert.", "cynical reason transgression ideology"),
    ("music", "Critique 'VIP backstage tables behind the DJ booth' destroying the collective egalitarian dancefloor.", "antagonism gaze class"),
    ("music", "Analyze why 'gatekeeping' in underground music scenes is simultaneously pathetic and structurally necessary.", "theft enjoyment community"),
    ("music", "Dissect 'AI-generated music' (Suno/Udio) — why flawless algorithmically generated songs feel eerily dead.", "objet a imperfection real"),
    ("music", "Critique 'TikTok 15-second chorus engineering' reducing entire albums to viral hook fragments.", "commodity fragment drive"),
    ("music", "Analyze 'Modular Synth' GAS (Gear Acquisition Syndrome): buying $8,000 of cables instead of finishing a track.", "objet a desire fetishism"),
    ("music", "Dissect 'Festival Fashion' where mass-produced bohemian outfits perform mandatory non-conformity.", "superego transgression conformity"),
    ("music", "Critique 'immersive Van Gogh projection exhibits' turning tortured madness into Instagram selfie rooms.", "sublime object commodity"),
    ("music", "Analyze why 'brutalist warehouse raves' became the exact aesthetic template for luxury flagship retail stores.", "transgression capitalism cooptation"),
    ("music", "Dissect 'Classical Urdu Ghazal' longing (*hijr* / unattainability of the beloved) through Lacan's *objet a* and courtly love.", "courtly love objet a desire"),
    ("music", "Critique 'NFT / Generative Art' booms promising artistic democracy while creating pure speculative casino tokens.", "sublime object commodity fetish"),
    ("music", "Analyze 'lo-fi vinyl crackle plugins' added digitally to sterile DAW tracks to simulate analog warmth.", "nostalgia real virtual"),
    ("music", "Dissect 'Post-Irony Meme Culture': hiding behind five layers of sarcasm so nobody can accuse you of caring.", "cynical reason distance"),
    ("music", "Critique 'Art Basel / Contemporary Art Fairs' where anti-capitalist banana-taped-to-wall stunts sell for millions.", "cynical reason sublime object"),
    ("music", "Analyze 'Ambient Music' as both a refuge from hyper-capitalist noise and a corporate wellness anesthetic.", "parallax ideology drive"),
    ("music", "Dissect 'Karaoke' and lip-syncing as joyful Lacanian interpassivity.", "interpassivity voice symbolic"),
    ("music", "Critique 'Superstar DJ' stadiums where 50,000 fans stare forward at LED visuals instead of dancing with each other.", "gaze spectacle big other"),
    ("music", "Analyze 'Ghostwriting and Ghost-Producing' in electronic music: the disembodied Big Other behind the brand.", "symbolic master fetishism"),
    ("music", "Dissect 'Sped-up / Slowed+Reverb' YouTube edits hijacking nostalgia for songs released last year.", "nostalgia time drive"),
    ("music", "Critique 'Brand-Sponsored Underground Boiler Rooms' (Red Bull / fashion houses funding 'rebel' culture).", "transgression ideology capital"),
    ("music", "Analyze why 'Sub-bass frequencies you feel in your sternum' bypass the Symbolic and hit the bodily Real.", "real voice body"),
    ("music", "Dissect 'Vinyl DJ purism vs Sync-button CDJs' as a classic fetishistic battle over visible labor.", "fetishism labor real"),
    ("music", "Critique 'Acoustic unplugged covers' stripping punk or metal songs of their antagonism for coffee-shop playlists.", "coffee without cream antagonism"),
    ("music", "Analyze 'Secret Rave Locations' texted 2 hours before midnight as a ritual manufacturing libidinal scarcity.", "desire prohibition secret"),
    ("music", "Dissect 'Auto-Tune' from Cher to hyperpop: embracing the synthetic voice rather than hiding it.", "real voice machine"),
    ("music", "Critique 'Biopic Movies of Rebel Musicians' (Bohemian Rhapsody, Bob Marley) sanitizing radical chaos into inspiring brand arcs.", "ideology sublime biography"),
    ("music", "Analyze 'Silent Discos' where hundreds dance in dead silence wearing glowing headphones.", "isolation symbolic real"),
    ("music", "Dissect 'Museum Audio Guides' telling you exactly what to feel in front of a painting.", "interpassivity big other"),
    ("music", "Critique 'Spotify Wrapped' turning a year of private emotional listening into shareable personality branding.", "big other gaze identity"),
]


def get_track_b_topics() -> list[dict]:
    """Return all curated Track B topics with balanced round-robin archetype assignment."""
    items = []
    for idx, (domain, prompt, grounding) in enumerate(RAW_TOPICS):
        arch = ARCHETYPES[idx % len(ARCHETYPES)]
        items.append(
            {
                "id": f"tb_{idx+1:03d}_{domain}",
                "domain": domain,
                "prompt": prompt,
                "grounding_terms": grounding,
                "archetype_id": arch["id"],
                "archetype_name": arch["name"],
                "archetype_instruction": arch["instruction"],
            }
        )
    return items


if __name__ == "__main__":
    from collections import Counter

    topics = get_track_b_topics()
    print(f"Total Track B topics: {len(topics)}")
    print("By domain:", Counter(t["domain"] for t in topics))
    print("By archetype:", Counter(t["archetype_id"] for t in topics))

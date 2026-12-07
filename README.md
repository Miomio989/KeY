v0.00.0.1:
- The very basic implementation. It doesn't follow the quality standards of the project yet, so the improvements are required to raise the project to the professional game development standards, as per the design direction and the constraints.

v0.00.0.2:
- Stage 1 "Gallows Hollow" (skull-moon night forest) rebuilt at target resolution (1366x768 viewport): parallax sky layer 1700x768, alpha foreground layer 2048x768, 8-frame animated gallows corpse + crow sheet.
- Stage 2 "Vermilion Shrine" (storm cliff + vermilion/gold shrine) rebuilt at target resolution: layer 1 (storm cliff, shimenawa rope, glowing glyphs) 1700x768, layer 2 (shrine, jade crystals, two guardian statues, slabs, blood trail) 2048x768 alpha, 3 lightning strips x 4 frames, 8-frame shrine front loop (mist, doorway flicker, shide, embers).
- New procedural stage pipeline (dev_assets/pipeline/stages): height-field 3D base -> normal/displacement maps -> supersampled vector shapes -> procedural brushwork -> toon shading -> post. Dev passes (albedo/normal/displacement/emissive/specular) in dev_assets/stages. Assets in assets/stages. Rebuild with: python3 dev_assets/pipeline/stages/build_stages.py <repo_root> [1|2|all]

v0.00.0.3:
- Reproduced both playable characters from ref/char1.png (Hanzo Hattori) and ref/char2.png (Charlotte) at target resolution (1366x768 SSF4 character scale: 512x512 RGBA cells, ~362px standing height, ground baseline locked at y=466) in the target Oriental-Gothic vibrant anime art direction.
- High-poly seamless watertight rigged 3D base models (zero detached limbs, zero floating parts) with 54-60+ bone hierarchical Armatures, analytical 2-bone Foot IK (no gliding feet), and secondary cloth/scarf/hair/skirt physics chains saved in dev_assets/models/char1_hanzo/ and dev_assets/models/char2_charlotte/ (.blend, .glb, .obj/.mtl) plus 5-angle close-up beauty turnarounds in dev_assets/turntables/.
- Baked 2048x2048 painterly multi-channel PBR/toon texture atlases (Albedo, Normal, Roughness, Specular, Displacement, Emissive) per character following texture_style_examples and target-style-visual aesthetics.
- Implemented Blender EEVEE Shader-to-RGB vibrant anime cel-painterly shading, uniform 3-point fighting-game studio lighting, thin dynamic-weight inverted-hull outlines, and Chinese-MMO-inspired HDR combat VFX (sword crescents, rapier lances, Baku'en Ryuu flame dragon pillar, Shizune smoke/seal & shurikens, Power Gradation pillar, Tri-Slash prism, Splash Fount volley, Crystal Rose starburst & petals).
- Rendered and organized 12 hardware-friendly (<=4096px) HD spritesheets (6 sheets per character), HD character portraits, and complete JSON frame/pivot/timing manifests in assets/characters/char1_hanzo/ (25 animations, 210 frames) and assets/characters/char2_charlotte/ (25 animations, 212 frames). Rebuild scripts in dev_assets/pipeline/.

v0.00.0.4 (work in progress - pushed iteratively):
- Both characters rebuilt from scratch as seamless SDF (smooth-union) bodies polygonised with marching cubes: zero detached limbs, anatomically proportioned, stylised closer to ref/char1 (Hanzo: dark-teal hooded shinobi, gold limb armour, red scarf & sash) and ref/char2 (Charlotte: steel plate over black bodysuit, blue tabard with gold trim, heels, cup-hilt rapier). Armour is built as dilated shells of the same limb primitives, so plates always hug the body. New 49/60-bone rigs with secondary chains; models in dev_assets/models (.blend/.glb/.obj) + anime face decals; pipeline in dev_assets/pipeline_v2.
- New motion system: all poses are authored in character space and solved with analytic 2-bone IK (legs and arms), toe-pivot foot anchoring (planted feet stay bit-exact on the floor, grounded relocations are auto-converted to stepping arcs), twist-minimising wrist solver, floor-penetration guard, PCHIP keyframing. Scarves, sashes, hair and tabard panels are simulated with verlet physics and body-capsule collision (no sine-wave swaying). `render_sprites_v2.py --check` reports planted-foot slip per animation.
- Remade all movesets (shinobi low guard + reverse-grip katana / fencer en-garde lunge + rapier; kicks, rolls, flips, throws, specials, supers, KO, victory) and re-rendered the spritesheets (512x512 cells, max 32 frames per animation, 6 sheets per character).

[Important: do NOT change anything below this line in the following document.]

# Project summary:

This repository contains a videogame development project.
**Name:** Keurimseun Yuporia
**Genre:** Fighting, 2D
**Language:** English only
**Source code langage:** Python 3.10.0, PyGame
**Technical details:** the engine uses 2D raster sprites (3D model base -> rendered animated sprites and vfx; the sprites are stored in efficiently-organized sheets while the 3D data is development-only resources). The rendered models are looking authentically like the examples of spritework from the refs included. The backgrounds are stored in raster, ready for parallax scrolling; their graphics assets were created with a mixture of tools: very basic 3D geometry built as a primary step, the vector tools as the secondary for fine work on shapes and details, then digital painting technique (simulation of brushwork done with Wacom tablet - textured brush strokes, digital simulation of oil/acrylic/watercolor painting technique, etc., to add smallest and finest complicate details where required) applied as a tertiary step for most complicated tasks, to work on the fine details or to retouch/fix small artifacts; any kind of postproduction can also be applied after this step. Some parts of the backgrounds can also be animated, with their moving parts (stored as frame sheets on their own, applied seamlessly onto background).
**Target audience**: Console gamers, Mobile gamers, Hardcore gamers (like those who likes Dark Souls or Ghosts'n'Goblins type of a game), Userbase in Japanese and South Korean market, adult men, otaku, anime fans, Visual Novel (VN) and Eroge games players, gacha gamers. Rating is R18+ (realistic depiction of combat scenes, though no explicit/full nudity).
**Production quality standards:** Same as in Tecmo Koei, Team Ninja, SNK Playmore, Kojima Production, FROM SOFTWARE, Square Enix, Konami, Square Enix, Capcom, Sega. This project is considered AAA-tier, with high budget, and shall be treated as such in terms of extra effort and quality checks put in every part of the development.
**System requirements and optimization:** Suitable for low-end systems such as a laptop with Mobile Intel 4 Series Express Chipset, or an old Android smartphone/Android tablet (but this specific version shall stay PC-oriented without mobile/touch controls).
**Target resolution:** 1366x768, on landscape aspect ratio; characters' size on screen: like in SSF4.
**Size constraints:** not more than 3 GB stored in the repository.
**Launching from:** key.py, as the main file (assuming the OS has Python installed)
**Extra resources in the repository:** 1) The base 3D models, textured and rigged (not a part of the game but as development resources) with any other related data that is not a part of game resources, 2) The concepts (references and key artworks, serving as a reference of visual designs only)
**Current Implementation:** Minimal, with just two modes: Player vs CPU, CPU vs CPU; up to 2 characters, up to 0 (none yet) stages in total. The implementation can be described as a demo version of a larger project, or a free distributed version of shareware videogame.

# Developer's memo:

The game is old-school (the best practices of 90s-2000s game design approach) mixed with modern Asian gamedesign (as in mobile games made in South Korea or Mainland China), is arcade-style, console-style (for PS3, PS Vita, Nintendo 3DS, Wii U) 2d fighting game. Technical implementation is close to KOF 13 (sprites rendered from 3D models).
Graphics are 2d, but implemented via render of 3D hi-poly models; the rendered sprites are saved as assets with all the textural, using shaders for anime-illustration look. Make sure the sprites look can't be distinguished from artworks from Pixiv, danbooru, etc.
For the base 3d models, use also normal maps, displacement maps, etc. - any means for accurate anime stylization.
All the base models and textures are to be saved in projects repo for later changes/adjustments.
Importantly, for animation:
- Make sure it is physically accurate! No gliding feet, etc.
- Save as many as frames as it takes, to keep the timings reasonable. For the longest animations, up to 32 frames is allowed.
The VFX resembles those from China-made videogames (online MMO, mobile games etc).
The characters artstyle must feature smooth and vibrant shading, with expressive specular highlights to read shapes better. Use smartly the colors, temperature, etc.
The animations shall also reflect distinctive personalities and manners, with charisma and body language.
The outline shall be artistically implemented (dynamical weight) very thin and barely visible: it is shading what reads.

**Overall resemblances:** Blaz Blue, Melty Blood, Samurai Shodown, KOF (but it's armed/melee combat, not unarmed)
**Combat styles/moves:** Inspired by DMC3, Bayonetta, Ninja gaiden Sigma, all for perfect choreography. The facial animation must be considered too, with anime-ish expressiveness
**Weapons:** can be katanas, jian, longswords, rapiers, sabres, scythes, spears, staves etc, can be dual-wield; can have secondary ranged (e.g. a small crossbow)
**The setting, lore, overall design universe:**Vampire: The Masquerade Bloodlines (for modern setting with mystical elements), Hellgate: London, E.Y.E: Divine Cybermancy (for cyberpunk + mystical), Shin Megami Tensei (NOT Persona, just SMT). Additionally, art direction is based on artistic juxtapositions: vibrant vs bleak, bright vs dark, etc., as per best practices in visual arts.
**Character design principles:** The characters are mostly female. Anime-stylized face and overall anime stylization combined with accurate anatomy. The sprites has accurate and authentic anime/illustrated look. Designs are: Oriental + Gothic; various types of fighters but all are 'oriental + anime style + gothic' more or less. The "oriental" implies mixture of diverse and organically-fused influences of various Asian cultures and aesthetical directions: buddhist, taoist, hindu, mixture of chinese and indian mythology and folclore, thai/burmese/laos mythology etc., as well as inclusions of ancient Roman/Greek and Hellenistic, anc.Macedonian, Mycenaean aesthetics, with varied and diverse influences by Babylonian, Accadian, Phoenician, Achaemenid, classical Arabic/Islamic (as in Arabic fairytales and "Aladdin"), all implemented in a gothic-stylized with elements of mildly Baroque/Neoclassical-stylized way adapted seamlessly and organically for the core art direction. Fanservice part of design includes specific items in attire: thighhighs or tights, above-elbow length gloves, thigh-high boots, high heels etc., think of it as the approach from Dead or Alive, Azur Lane etc.; additionally, the overall aesthetics has a mild influence by Frazetta and Boris Vallejo tarot designs, or by retro/80s/90s anime aesthetic in general.
**The art direction:** Both dark-gothic and vibrant, like it were implemented in Heretic (1994) and Hexen (by Raven Software); designs also mildly influenced by Dark Souls (FROM SOFTWARE), so it's generally has a feel of a serious and dark universe, NOT oversweetened and NOT sanitized. The designs also has the feel of 80s-90s anime and old VNs.
**Soundtrack:** Implement the tracks as a professional, creative, senior-level composer and DJ, making it studio-quality, production-ready.
Do the work to the production standards, craftsmanship and quality-control level of:
- Daft Punk
- Frank Klepacki
- Lazerhawk
What to emulate: Their melodic craft, arrangement density, sound-design detail and mix-and-master quality; Every section should have a purpose; nothing is a placeholder loop.
Sample rate: 44.1 kHz, 16- or 24-bit stereo.
The overall idea of the game soundtrack: it is amazing, mindblowing, hypnotizing, captivating tracks of the following genres: breakbeat, progressive techno, techno-trance, rave, hard techno.
Comparable existing products (to study them and NOT to clone them): Frank Clepacki (e.g. C&C OSTs) — borrow: the rhythmical, repeating parts with hypnotizing effects; Quake III Arena OST (e.g. Frontline Assembly, Sonic Mayhem) — borrow: approach to hard, aggressive, brutal techno; Payday 2 Beta ost (assault tracks especially), Tekken 6 Synthetic Pulse OST, Vocaloid Techno music producers (such as AVtechNO or Wowaka, though your current project has none of vocal), the rhythmical Touhou Project BGMs, and the like.
It shall be designed/composed exactly as a soundtrack for a game (Action game / Fighting game)
Features of the soundtrack:
- It is looped for the game
- A variety of distinct sections (A, B, bridge, etc.) with clear transitions
- A memorable lead melody / motif that returns in varied form
- Harmony with at least one deliberate modulation or reharmonisation
- Drums / percussion with humanised timing and velocity
- Bass line that locks with the groove
- Stereo image: pads wide, bass and kick centred
Length: varied, in range between 1 and 4 minutes.
Instrumentation: whatever goes for the idea. No vocal.
Sound design: warm, slightly detuned oscillators, filter envelopes, subtle reverb and delay sends.
Music theory respected: rhythmic variety, phrase lengths in 4 / 8 / 16 bars. Velocity, timing and filter automation so nothing sounds mechanical. Proper gain staging, EQ separation and bus compression. Fade-in/out and click-free edits (zero-crossing or short crossfades). In terms of the theory mastery, knowledge and approach: inspiration from the classical music, from traditional/folk music etc., applying and adjusting the best practices seamlessly for the composition of the target genre.

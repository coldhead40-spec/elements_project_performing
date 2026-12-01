# TouchDesigner: paste into a Text DAT and Run Script ONCE (run it again after every change).
# POSE version: works with main_poses.py (channels match_fire / match_air / ...).
# Text appears ONLY at the start (intro, before the avatars); none while the visitor follows the avatars.
#
#   painting -> intro text -> [ avatar FIRE  -> visitor strikes the pose -> match >= 70% held -> fire animation  ]
#               [ avatar AIR   -> ...                                                              ]
#               [ avatar WATER -> ...                                                              ]
#               [ avatar EARTH -> ...                                                              ]
#            -> painting (re-arms when the visitor has left)
#
# Needs: oscin1 (port 9000), experience_switch, text1, cross2, switch_avatar,
#        avatar_fire/air/water/earth, fire/air/water/earth (Movie File In), level1..level4.
net = parent()

# ------------- names in YOUR network (edit ONLY here) -------------
ORDER         = ['fire', 'air', 'water', 'earth']                 # order shown to the visitor
LEVELS        = {'fire': 'level1', 'air': 'level2', 'water': 'level3', 'earth': 'level4'}
MOVIES        = {'fire': 'fire', 'air': 'air', 'water': 'water', 'earth': 'earth'}              # element animations
AVATARS       = {'fire': 'avatar_fire', 'air': 'avatar_air', 'water': 'avatar_water', 'earth': 'avatar_earth'}
AVATAR_SWITCH = 'switch_avatar'
AVATAR_INDEX  = {'fire': 0, 'air': 1, 'water': 2, 'earth': 3}      # input ORDER of switch_avatar
# --------------------------------------------------------------------

HEADER = "\n".join(f"{n} = {v!r}" for n, v in [
    ('ORDER', ORDER), ('LEVELS', LEVELS), ('MOVIES', MOVIES), ('AVATARS', AVATARS),
    ('AVATAR_SWITCH', AVATAR_SWITCH), ('AVATAR_INDEX', AVATAR_INDEX)]) + "\n"

CODE = r'''
# ---------------- tuning ----------------
INTRO_TEXT    = "Which element are you?\nFollow each shadow and strike the pose."
SWITCH_INDEX  = {'painting': 0,   # cross2      (painting only)
                 'intro':    1,   # over_question (text)
                 'guide':    2,   # over_guide  (avatar to follow)
                 'reward':   3}   # comp1       (element animations)
START_AFTER   = 1.0    # s a person must be in view before the intro text appears
INTRO_TIME    = 4.0    # s the intro text stays, then the first avatar (fire) appears
PASS_SCORE    = 0.70   # match_<element> (0..1) needed to count as "right"
HOLD_TIME     = 1.5    # s the pose must be held at >= PASS_SCORE
GUIDE_TIMEOUT = 90.0   # s on one avatar without success -> back to painting (0 = never)
REWARD_TIME   = 10.0   # s the element animation plays
FADE_IN, FADE_OUT = 1.5, 1.5
LEAVE_AFTER   = 5.0    # s without a person in view -> back to the painting
REARM_AFTER   = 2.0    # s the painting needs the space empty before a new run can start
# ----------------------------------------

S = {'state': None, 'prev': None, 't0': 0.0, 'seen': 0.0, 'absent': 0.0,   #script dictionary (memory)
     'step': 0, 'hold': 0.0, 'wait_leave': True,
     'lvl': {e: 0.0 for e in ORDER}}   

def val(name):                      #function that retrieves gesture correspondance values
    c = op('oscin1')[name]
    return float(c.eval()) if c is not None else 0.0

def say(txt):      #function that updates the text displayed by the text1 TOP, only if  new text is different from current.
    t = op('text1')
    if t.par.text.eval() != txt:
        t.par.text = txt

def restart(name):        #restarts a video from its configured cue point in a Movie File In TOP
    """Jump a Movie File In TOP back to its cue point so the clip starts from frame 0."""
    try:
        op(name).par.cuepulse.pulse()
    except Exception as err:
        debug('could not restart', name, err)

def current():           #returns the current element of the experience according to the current step.
    return ORDER[min(S['step'], len(ORDER) - 1)]

def goto(state):
    S['state'], S['t0'], S['hold'] = state, absTime.seconds, 0.0   #update state in dictionary
    if state == 'painting':                    #first scene - painting
        S['step'], S['seen'], S['wait_leave'] = 0, 0.0, True
        say('')
    elif state == 'intro':            #intro - show text
        say(INTRO_TEXT)
    elif state == 'guide':            #show avatars
        say('')                                   # no text while the visitor follows the avatars
        e = current()
        op(AVATAR_SWITCH).par.index = AVATAR_INDEX[e] #here it changes the AVATAR_SWITCH
        restart(AVATARS[e])
    elif state == 'reward':        #play animation
        restart(MOVIES[current()])
    me.store('step', S['step'])    #store values in local storage so they are accessible by other OPs
    me.store('progress', 0.0)

def skip():  #used to skip gesture detection - Only for testing
    """Test without the camera: op('experience_logic').module.skip()  -> unlocks the current element."""
    if S['state'] == 'guide':
        goto('reward')

def onFrameEnd(frame):   #MAIN EXPERIENCE LOGIC
    now = absTime.seconds
    if S['state'] is None:
        S['prev'] = now
        op('text1').par.text = ''                 # start clean; the intro text appears later
        goto('painting')
    dt = min(now - S['prev'], 0.2)
    S['prev'] = now

    present = val('present') > 0.5          #checks for if user detected. present is a boolean variable
    S['absent'] = 0.0 if present else S['absent'] + dt
    state = S['state']
    elapsed = now - S['t0']

    if state == 'painting':   #painting displayed while waiting - manages the beginning of the sequence
        if S['wait_leave']:
            if S['absent'] >= REARM_AFTER:
                S['wait_leave'] = False
        else:
            S['seen'] = S['seen'] + dt if present else 0.0
            if S['seen'] >= START_AFTER:
                goto('intro')

    elif state == 'intro':    #if user leaves it goes back to the previous state. Else it displays intro via 'goto' function
        if S['absent'] >= LEAVE_AFTER:
            goto('painting')
        elif elapsed >= INTRO_TIME:
            goto('guide')

    elif state == 'guide':
        e = current()
        if S['absent'] >= LEAVE_AFTER or (GUIDE_TIMEOUT and elapsed >= GUIDE_TIMEOUT):
            goto('painting')
        else:
            m = val('match_' + e)                       # 0..1, how well the visitor matches this pose
            if m >= PASS_SCORE:
                S['hold'] += dt
            else:
                S['hold'] = max(0.0, S['hold'] - 2 * dt)    # a brief dip drains the timer instead of resetting it
            me.store('progress', min(1.0, S['hold'] / HOLD_TIME))   # available if you ever want a visual cue
            if S['hold'] >= HOLD_TIME:
                goto('reward')

    elif state == 'reward':
        if S['absent'] >= LEAVE_AFTER:
            goto('painting')
        elif elapsed >= REWARD_TIME:
            S['step'] += 1
            goto('guide' if S['step'] < len(ORDER) else 'painting')

    # fade each element animation: only the unlocked one, and it fades out before the reward ends
    el = now - S['t0']
    for e in ORDER:
        on = (S['state'] == 'reward' and e == current()) #no fading
        S['lvl'][e] = 1.0 if on else 0.0
        me.store('lvl_' + e, S['lvl'][e])

    # which input of experience_switch is visible
    shown = 'reward' if any(v > 0.01 for v in S['lvl'].values()) else S['state']
    if op('experience_switch').par.index.eval() != SWITCH_INDEX[shown]:
        op('experience_switch').par.index = SWITCH_INDEX[shown]
    return
'''

ex = net.op('experience_logic') or net.create(executeDAT, 'experience_logic')
ex.text = HEADER + CODE
ex.par.active = True
ex.par.frameend = True          # if this line errors: tick "Frame End" and "Active" on the DAT by hand

# every Level TOP reads its opacity from the experience (same mapping as LEVELS above)
for el, lvl in LEVELS.items():
    p = net.op(lvl).par.opacity
    p.expr = f"op('experience_logic').fetch('lvl_{el}', 0)"
    p.mode = ParMode.EXPRESSION

c = net.op('cross2').par.cross  # painting only
c.mode = ParMode.CONSTANT
c.val = 0
net.op('text1').par.text = ''   # clear any leftover text
print('experience_logic ready; oscin1 channels:', len(net.op('oscin1').chans()))

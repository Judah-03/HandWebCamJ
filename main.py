import cv2
import mediapipe as mp
import numpy as np
import os
import time
from collections import deque


# ==========================
# MEDIA PIPE
# ==========================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)



# ==========================
# CAMERA
# ==========================

camera=cv2.VideoCapture(0)

canvas=None


points=deque(maxlen=7)

previous_point=None



# ==========================
# CONFIG
# ==========================

brush_color=(255,0,255)
brush_size=8


colors=[
    ((0,0,255),"RED"),
    ((255,0,0),"BLUE"),
    ((0,255,0),"GREEN"),
    ((0,255,255),"YELLOW"),
    ((0,0,0),"ERASE")
]


save_folder="drawings"

os.makedirs(save_folder,exist_ok=True)



fps=0
prev_time=0



# ==========================
# GESTURE
# ==========================

def drawing_mode(hand):

    index=hand.landmark[8]
    index2=hand.landmark[6]

    middle=hand.landmark[12]
    middle2=hand.landmark[10]

    ring=hand.landmark[16]
    ring2=hand.landmark[14]

    pinky=hand.landmark[20]
    pinky2=hand.landmark[18]


    return(
        index.y < index2.y and
        middle.y > middle2.y and
        ring.y > ring2.y and
        pinky.y > pinky2.y
    )



# ==========================
# MAIN
# ==========================

while True:


    success,frame=camera.read()

    if not success:
        break


    frame=cv2.flip(frame,1)


    if canvas is None:
        canvas=np.zeros_like(frame)



    h,w,_=frame.shape



    # ======================
    # MODERN HEADER
    # ======================


    overlay=frame.copy()


    cv2.rectangle(
        overlay,
        (0,0),
        (w,120),
        (15,15,25),
        -1
    )


    frame=cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0
    )



    # TITLE

    cv2.putText(
        frame,
        "AIR CANVAS AI",
        (30,45),
        cv2.FONT_HERSHEY_DUPLEX,
        1.2,
        (255,255,255),
        2
    )


    cv2.putText(
        frame,
        "Gesture Drawing Studio",
        (35,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180,180,180),
        1
    )




    # ======================
    # PALETTE MODERNE
    # ======================


    for i,(color,name) in enumerate(colors):


        x=250+i*100
        y=40


        cv2.circle(
            frame,
            (x,y),
            32,
            color,
            -1
        )


        if brush_color==color:

            cv2.circle(
                frame,
                (x,y),
                38,
                (255,255,255),
                3
            )


        cv2.putText(
            frame,
            name,
            (x-25,95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255,255,255),
            1
        )




    # ======================
    # TRACKING
    # ======================


    rgb=cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    result=hands.process(rgb)



    mode="WAITING"


    if result.multi_hand_landmarks:


        for hand in result.multi_hand_landmarks:


            # landmarks discret

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(
                    color=(0,255,255),
                    thickness=2
                ),
                mp_draw.DrawingSpec(
                    color=(255,0,255),
                    thickness=2
                )
            )


            index=hand.landmark[8]


            x=int(index.x*w)
            y=int(index.y*h)



            # curseur premium

            cv2.circle(
                frame,
                (x,y),
                12,
                (255,255,255),
                2
            )


            cv2.circle(
                frame,
                (x,y),
                5,
                brush_color,
                -1
            )



            # palette

            if y<120:

                choice=(x-250)//100


                if 0<=choice<len(colors):

                    brush_color=colors[choice][0]



            if drawing_mode(hand):


                mode="DRAWING"


                points.append(
                    (x,y)
                )


                if len(points)>1:


                    sx=int(
                        np.mean(
                            [p[0] for p in points]
                        )
                    )


                    sy=int(
                        np.mean(
                            [p[1] for p in points]
                        )
                    )


                    if previous_point:


                        # effet glow

                        cv2.line(
                            canvas,
                            previous_point,
                            (sx,sy),
                            brush_color,
                            brush_size+10,
                        )


                        cv2.line(
                            canvas,
                            previous_point,
                            (sx,sy),
                            brush_color,
                            brush_size,
                            cv2.LINE_AA
                        )


                    previous_point=(sx,sy)



            else:

                previous_point=None
                points.clear()



    else:

        previous_point=None
        points.clear()



    # fusion

    frame=cv2.add(
        frame,
        canvas
    )



    # ======================
    # STATUS PANEL
    # ======================


    cv2.rectangle(
        frame,
        (20,150),
        (300,280),
        (20,20,30),
        -1
    )


    cv2.putText(
        frame,
        "STATUS",
        (40,180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200,200,200),
        1
    )


    cv2.putText(
        frame,
        mode,
        (40,220),
        cv2.FONT_HERSHEY_DUPLEX,
        1,
        (0,255,0),
        2
    )


    cv2.putText(
        frame,
        f"Brush : {brush_size}px",
        (40,255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255,255,255),
        1
    )




    # FPS

    current=time.time()

    fps=int(1/(current-prev_time))

    prev_time=current


    cv2.putText(
        frame,
        f"FPS {fps}",
        (w-150,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,255),
        2
    )




    # footer

    cv2.rectangle(
        frame,
        (0,h-45),
        (w,h),
        (15,15,25),
        -1
    )


    cv2.putText(
        frame,
        "C Clear   |   S Save   |   +/- Brush   |   Q Exit",
        (30,h-15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220,220,220),
        1
    )



    cv2.imshow(
        "AIR CANVAS AI PRO",
        frame
    )



    key=cv2.waitKey(1)


    if key==ord("q"):
        break


    if key==ord("c"):
        canvas=np.zeros_like(frame)


    if key==ord("s"):

        filename=f"{save_folder}/drawing_{int(time.time())}.png"

        cv2.imwrite(
            filename,
            canvas
        )

        print("Saved:",filename)



    if key==ord("+"):
        brush_size+=2


    if key==ord("-"):
        brush_size=max(2,brush_size-2)



camera.release()
cv2.destroyAllWindows()
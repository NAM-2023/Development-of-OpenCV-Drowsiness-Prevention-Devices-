import cv2  # OpenCV 라이브러리 불러오기
from gpiozero import Buzzer  # GPIO 부저 제어 라이브러리 불러오기
import time  # 시간 관련 라이브러리 불러오기

buzzerPin = Buzzer(16)  # GPIO 16번 핀에 연결된 부저 객체 생성

def main():

    camera = cv2.VideoCapture(-1)  # 웹캠 연결 및 열기

    camera.set(3, 640)  # 카메라 가로 해상도 설정
    camera.set(4, 480)  # 카메라 세로 해상도 설정

    # Haar Cascade 얼굴 및 눈 인식 XML 파일 경로 지정
    face_xml = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    eye_xml = cv2.data.haarcascades + 'haarcascade_eye.xml'

    # 얼굴 및 눈 인식 분류기 생성
    face_cascade = cv2.CascadeClassifier(face_xml)
    eye_cascade = cv2.CascadeClassifier(eye_xml)

    while(camera.isOpened()):  # 카메라가 열려있는 동안 반복 실행

        _, image = camera.read()  # 웹캠 프레임 읽기

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # 컬러 영상을 흑백 영상으로 변환

        
        faces = face_cascade.detectMultiScale(  # 얼굴 탐지 수행
            gray,
            scaleFactor=1.1,  # 탐지 크기 비율 설정
            minNeighbors=5,  # 최소 인접 객체 수 설정
            minSize=(100,100),  # 최소 얼굴 크기 설정
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        print("faces detected Number: " + str(len(faces)))  # 탐지된 얼굴 수 출력

        if len(faces):  # 얼굴이 검출되면

            for (x, y, w, h) in faces:  # 얼굴 좌표 반복 처리

                
                cv2.rectangle(image, (x,y), (x+w,y+h), (255,0,0), 2) # 얼굴 영역에 파란색 사각형 표시

                
                face_gray = gray[y:y+h, x:x+w] # 얼굴 영역 흑백 이미지 추출
                face_color = image[y:y+h, x:x+w] # 얼굴 영역 컬러 이미지 추출

                
                eyes = eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=5) # 얼굴 내부에서 눈 탐지 수행

                
                if len(eyes) <= 1:  # 눈 개수가 1개 이하이면 졸음 상태로 판단
                    buzzerPin.on()  # 부저 켜기
                else:
                    buzzerPin.off()  # 부저 끄기

                for (ex, ey, ew, eh) in eyes:  # 눈 좌표 반복 처리
                    cv2.rectangle(face_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2) # 눈 영역에 초록색 사각형 표시

        cv2.imshow('result', image)  # 결과 영상 출력

       
        if cv2.waitKey(1) == ord('q'): break # q 키 입력 시 반복 종료
            

    cv2.destroyAllWindows()  # 모든 OpenCV 창 닫기
    buzzerPin.off()  # 프로그램 종료 시 부저 끄기

# 프로그램 시작
if __name__ == '__main__': main()
#include <android_native_app_glue.h>
#include <android/log.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <cmath>
#include <algorithm>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,"IMAD3D",__VA_ARGS__)
static const char* VS = R"(#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main(){ gl_Position=uMVP*vec4(aPos,1.0); })";
static const char* FS = R"(#version 300 es
precision mediump float;
uniform vec4 uColor;
out vec4 fragColor;
void main(){ fragColor=uColor; })";

struct Mat { float v[16]; };
static Mat ident(){ Mat m{}; m.v[0]=m.v[5]=m.v[10]=m.v[15]=1; return m; }
static Mat mul(const Mat&a,const Mat&b){ Mat r{}; for(int c=0;c<4;c++)for(int row=0;row<4;row++)for(int k=0;k<4;k++)r.v[c*4+row]+=a.v[k*4+row]*b.v[c*4+k]; return r; }
static Mat translate(float x,float y,float z){ Mat m=ident();m.v[12]=x;m.v[13]=y;m.v[14]=z;return m; }
static Mat scale(float x,float y,float z){ Mat m=ident();m.v[0]=x;m.v[5]=y;m.v[10]=z;return m; }
static Mat rotateY(float a){ Mat m=ident();float c=cosf(a),s=sinf(a);m.v[0]=c;m.v[2]=-s;m.v[8]=s;m.v[10]=c;return m; }
static Mat rotateX(float a){ Mat m=ident();float c=cosf(a),s=sinf(a);m.v[5]=c;m.v[6]=s;m.v[9]=-s;m.v[10]=c;return m; }
static Mat perspective(float f,float aspect,float n,float z){ Mat m{};float q=1.0f/tanf(f*0.5f);m.v[0]=q/aspect;m.v[5]=q;m.v[10]=(z+n)/(n-z);m.v[11]=-1;m.v[14]=(2*z*n)/(n-z);return m; }

static const float cube[] = {
-0.5f,-0.5f,0.5f, 0.5f,-0.5f,0.5f, 0.5f,0.5f,0.5f, -0.5f,-0.5f,0.5f, 0.5f,0.5f,0.5f, -0.5f,0.5f,0.5f,
0.5f,-0.5f,-0.5f, -0.5f,-0.5f,-0.5f, -0.5f,0.5f,-0.5f, 0.5f,-0.5f,-0.5f, -0.5f,0.5f,-0.5f, 0.5f,0.5f,-0.5f,
-0.5f,-0.5f,-0.5f, -0.5f,-0.5f,0.5f, -0.5f,0.5f,0.5f, -0.5f,-0.5f,-0.5f, -0.5f,0.5f,0.5f, -0.5f,0.5f,-0.5f,
0.5f,-0.5f,0.5f, 0.5f,-0.5f,-0.5f, 0.5f,0.5f,-0.5f, 0.5f,-0.5f,0.5f, 0.5f,0.5f,-0.5f, 0.5f,0.5f,0.5f,
-0.5f,0.5f,0.5f, 0.5f,0.5f,0.5f, 0.5f,0.5f,-0.5f, -0.5f,0.5f,0.5f, 0.5f,0.5f,-0.5f, -0.5f,0.5f,-0.5f,
-0.5f,-0.5f,-0.5f, 0.5f,-0.5f,-0.5f, 0.5f,-0.5f,0.5f, -0.5f,-0.5f,-0.5f, 0.5f,-0.5f,0.5f, -0.5f,-0.5f,0.5f
};
static float terrainHeight(int x,int z){
 float h=0.0f;
 h+=1.15f*expf(-((x-7)*(x-7)+(z+5)*(z+5))/34.0f);
 h+=0.85f*expf(-((x+8)*(x+8)+(z+8)*(z+8))/28.0f);
 h+=0.42f*sinf(x*0.55f+z*0.22f)*cosf(z*0.38f);
 return floorf(h+0.5f);
}
struct Renderer {
 EGLDisplay display=EGL_NO_DISPLAY; EGLSurface surface=EGL_NO_SURFACE; EGLContext context=EGL_NO_CONTEXT;
 GLuint program=0,vbo=0; GLint mvpLoc=-1,colorLoc=-1; int width=1,height=1;
 float yaw=0.35f,pitch=0.20f,lastX=0,lastY=0; bool dragging=false;
 bool init(ANativeWindow* w){
  display=eglGetDisplay(EGL_DEFAULT_DISPLAY); if(display==EGL_NO_DISPLAY||!eglInitialize(display,0,0))return false;
  const EGLint attrs[]={EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_SURFACE_TYPE,EGL_WINDOW_BIT,EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,EGL_BLUE_SIZE,8,EGL_DEPTH_SIZE,24,EGL_NONE};
  EGLConfig cfg; EGLint count; if(!eglChooseConfig(display,attrs,&cfg,1,&count)||!count)return false;
  const EGLint ca[]={EGL_CONTEXT_CLIENT_VERSION,3,EGL_NONE}; context=eglCreateContext(display,cfg,EGL_NO_CONTEXT,ca);
  surface=eglCreateWindowSurface(display,cfg,w,nullptr); if(context==EGL_NO_CONTEXT||surface==EGL_NO_SURFACE)return false;
  if(!eglMakeCurrent(display,surface,surface,context))return false;
  eglQuerySurface(display,surface,EGL_WIDTH,&width);eglQuerySurface(display,surface,EGL_HEIGHT,&height);
  auto compile=[](GLenum type,const char* src){GLuint s=glCreateShader(type);glShaderSource(s,1,&src,nullptr);glCompileShader(s);GLint ok=0;glGetShaderiv(s,GL_COMPILE_STATUS,&ok);if(!ok){char b[1024];glGetShaderInfoLog(s,1024,nullptr,b);LOGI("shader: %s",b);}return s;};
  GLuint vs=compile(GL_VERTEX_SHADER,VS),fs=compile(GL_FRAGMENT_SHADER,FS);program=glCreateProgram();glAttachShader(program,vs);glAttachShader(program,fs);glLinkProgram(program);glDeleteShader(vs);glDeleteShader(fs);
  GLint linked=0;glGetProgramiv(program,GL_LINK_STATUS,&linked);if(!linked)return false;
  glGenBuffers(1,&vbo);glBindBuffer(GL_ARRAY_BUFFER,vbo);glBufferData(GL_ARRAY_BUFFER,sizeof(cube),cube,GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,3*sizeof(float),(void*)0);
  mvpLoc=glGetUniformLocation(program,"uMVP");colorLoc=glGetUniformLocation(program,"uColor");
  glEnable(GL_DEPTH_TEST);glEnable(GL_CULL_FACE);glCullFace(GL_BACK);glClearColor(0.48f,0.72f,0.96f,1);return true;
 }
 void drawCube(const Mat& vp,float x,float y,float z,float sx,float sy,float sz,float r,float g,float b){
  Mat model=mul(translate(x,y,z),scale(sx,sy,sz));Mat mvp=mul(vp,model);
  glUniformMatrix4fv(mvpLoc,1,GL_FALSE,mvp.v);glUniform4f(colorLoc,r,g,b,1);glDrawArrays(GL_TRIANGLES,0,36);
 }
 void tree(const Mat& vp,float x,float y,float z){
  drawCube(vp,x,y+1.0f,z,0.34f,2.0f,0.34f,0.43f,0.25f,0.10f);
  drawCube(vp,x,y+2.15f,z,1.7f,1.35f,1.7f,0.12f,0.48f,0.16f);
  drawCube(vp,x,y+2.85f,z,1.15f,1.0f,1.15f,0.16f,0.55f,0.18f);
  drawCube(vp,x,y+1.85f,z,1.35f,0.85f,1.35f,0.10f,0.42f,0.13f);
 }
 void house(const Mat& vp,float x,float y,float z){
  drawCube(vp,x,y+1.0f,z,2.5f,2.0f,2.5f,0.66f,0.43f,0.24f);
  drawCube(vp,x,y+2.18f,z,2.9f,0.55f,2.9f,0.42f,0.16f,0.12f);
  drawCube(vp,x,y+0.65f,z+1.27f,0.52f,1.3f,0.08f,0.20f,0.11f,0.06f);
  drawCube(vp,x-0.65f,y+1.25f,z+1.28f,0.42f,0.42f,0.08f,0.40f,0.76f,0.90f);
  drawCube(vp,x+0.65f,y+1.25f,z+1.28f,0.42f,0.42f,0.08f,0.40f,0.76f,0.90f);
 }
 void render(){
  if(surface==EGL_NO_SURFACE)return;
  glViewport(0,0,width,height);glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);glUseProgram(program);
  Mat proj=perspective(1.02f,(float)width/(float)std::max(1,height),0.1f,100.0f);
  Mat view=mul(rotateX(pitch),mul(rotateY(yaw),translate(0,-2.6f,-13.5f)));Mat vp=mul(proj,view);
  // Minecraft-style voxel ground: grass caps, visible dirt layers, and stone below.
  for(int x=-11;x<=11;x++)for(int z=-11;z<=11;z++){
   float h=terrainHeight(x,z);
   for(int layer=-3;layer<(int)h;layer++){
    if(layer<(int)h-2)drawCube(vp,(float)x,layer+0.5f,(float)z,1,1,1,0.43f,0.40f,0.34f);
    else drawCube(vp,(float)x,layer+0.5f,(float)z,1,1,1,0.40f,0.27f,0.15f);
   }
   drawCube(vp,(float)x,h+0.12f,(float)z,1.015f,0.25f,1.015f,0.22f,0.62f,0.20f);
  }
  // A shallow blue lake at the edge of the meadow.
  for(int x=5;x<=9;x++)for(int z=7;z<=10;z++)drawCube(vp,x,-0.02f,z,0.98f,0.10f,0.98f,0.12f,0.48f,0.82f);
  // Dense, unmistakable block trees around the clearing.
  tree(vp,-7,terrainHeight(-7,1)+0.18f,1); tree(vp,-5,terrainHeight(-5,5)+0.18f,5);
  tree(vp,7,terrainHeight(7,2)+0.18f,2); tree(vp,9,terrainHeight(9,-1)+0.18f,-1);
  tree(vp,-9,terrainHeight(-9,-5)+0.18f,-5); tree(vp,4,terrainHeight(4,-8)+0.18f,-8);
  // Small Minecraft village with paths, doors and windows.
  house(vp,-2.8f,terrainHeight(-3,-3),-3);
  house(vp,3.8f,terrainHeight(4,-4),-4);
  for(int z=-1;z<=4;z++)drawCube(vp,0,terrainHeight(0,z)+0.03f,z,0.72f,0.08f,0.72f,0.53f,0.50f,0.44f);
  // Distant blocky hills frame the horizon.
  for(int x=-12;x<=12;x++){
   int ridge=(int)(2+2*(0.5f+0.5f*sinf(x*0.55f)));
   for(int k=0;k<ridge;k++)drawCube(vp,x,0.2f+k,-14,1.0f,1.0f,1.0f,0.35f,0.49f,0.28f);
   drawCube(vp,x,0.2f,-15,1.0f,1.0f,1.0f,0.32f,0.46f,0.26f);
  }
  // Floating square clouds and bright square sun.
  drawCube(vp,-5,8,-18,4.0f,0.7f,1.6f,0.96f,0.97f,1.0f);
  drawCube(vp,2,9,-20,5.0f,0.7f,1.6f,0.98f,0.98f,1.0f);
  drawCube(vp,8,7,-18,3.2f,0.7f,1.5f,0.97f,0.98f,1.0f);
  drawCube(vp,8,7,-28,2.8f,2.8f,0.5f,1.0f,0.88f,0.35f);
  eglSwapBuffers(display,surface);
 }
 void shutdown(){if(display!=EGL_NO_DISPLAY){eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);if(context!=EGL_NO_CONTEXT)eglDestroyContext(display,context);if(surface!=EGL_NO_SURFACE)eglDestroySurface(display,surface);eglTerminate(display);}display=EGL_NO_DISPLAY;surface=EGL_NO_SURFACE;context=EGL_NO_CONTEXT;}
};
static void handle_cmd(android_app* app,int32_t cmd){auto*r=(Renderer*)app->userData;if(cmd==APP_CMD_INIT_WINDOW&&app->window){if(!r->init(app->window))LOGI("EGL init failed");}else if(cmd==APP_CMD_TERM_WINDOW)r->shutdown();}
static int32_t handle_input(android_app* app,AInputEvent* e){
 auto*r=(Renderer*)app->userData;
 if(AInputEvent_getType(e)==AINPUT_EVENT_TYPE_MOTION){
  int action=AMotionEvent_getAction(e)&AMOTION_EVENT_ACTION_MASK;float x=AMotionEvent_getX(e,0),y=AMotionEvent_getY(e,0);
  if(action==AMOTION_EVENT_ACTION_DOWN){r->dragging=true;r->lastX=x;r->lastY=y;}
  else if(action==AMOTION_EVENT_ACTION_MOVE&&r->dragging){
   r->yaw+=(x-r->lastX)*0.006f;
   r->pitch=std::max(-1.48f,std::min(1.48f,r->pitch+(y-r->lastY)*0.006f));
   r->lastX=x;r->lastY=y;
  }else if(action==AMOTION_EVENT_ACTION_UP||action==AMOTION_EVENT_ACTION_CANCEL)r->dragging=false;
  return 1;
 }
 return 0;
}
void android_main(android_app* app){app_dummy();Renderer renderer;app->userData=&renderer;app->onAppCmd=handle_cmd;app->onInputEvent=handle_input;while(true){int events;android_poll_source* source;while(ALooper_pollOnce(renderer.surface==EGL_NO_SURFACE?-1:0,nullptr,&events,(void**)&source)>=0){if(source)source->process(app,source);if(app->destroyRequested){renderer.shutdown();return;}}if(renderer.surface!=EGL_NO_SURFACE)renderer.render();}}

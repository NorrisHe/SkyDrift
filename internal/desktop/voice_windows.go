package desktop

import (
	"errors"
	"runtime"

	ole "github.com/go-ole/go-ole"
	"github.com/go-ole/go-ole/oleutil"
	w "github.com/zzl/go-win32api/v2/win32"
)

func dispatch(name string) (*ole.IDispatch, error) {
	obj, err := oleutil.CreateObject(name)
	if err != nil {
		return nil, err
	}
	defer obj.Release()
	return obj.QueryInterface(ole.IID_IDispatch)
}

func synth(text string) ([]byte, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if w.CoInitializeEx(nil, w.COINIT_MULTITHREADED) < 0 {
		return nil, errors.New("speech COM initialization failed")
	}
	defer w.CoUninitialize()
	voice, err := dispatch("SAPI.SpVoice")
	if err != nil {
		return nil, err
	}
	defer voice.Release()
	stream, err := dispatch("SAPI.SpMemoryStream")
	if err != nil {
		return nil, err
	}
	defer stream.Release()
	format, err := dispatch("SAPI.SpAudioFormat")
	if err != nil {
		return nil, err
	}
	defer format.Release()
	if _, err = oleutil.PutProperty(format, "Type", 18); err != nil {
		return nil, err
	}
	if _, err = oleutil.PutPropertyRef(stream, "Format", format); err != nil {
		return nil, err
	}
	if _, err = oleutil.PutProperty(voice, "AllowAudioOutputFormatChangesOnNextSet", false); err != nil {
		return nil, err
	}
	if _, err = oleutil.PutPropertyRef(voice, "AudioOutputStream", stream); err != nil {
		return nil, err
	}
	if _, err = oleutil.CallMethod(voice, "Speak", text, 16); err != nil {
		return nil, err
	}
	data, err := oleutil.CallMethod(stream, "GetData")
	if err != nil {
		return nil, err
	}
	defer data.Clear()
	arr := data.ToArray()
	if arr == nil {
		return nil, errors.New("SAPI returned no PCM")
	}
	return arr.ToByteArray(), nil
}
